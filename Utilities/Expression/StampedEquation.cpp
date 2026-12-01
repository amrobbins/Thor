#include "Utilities/Expression/StampedEquation.h"
#include "Utilities/TensorOperations/DeepLearning/CudnnTensorContract.h"
#include "Utilities/ComputeTopology/MachineEvaluator.h"
#include "Utilities/Common/GpuMemoryDiagnostics.h"
#include "Utilities/Common/ReusableEventPool.h"
#include "Utilities/Common/TimingContestHold.h"
#include "Utilities/CudaDriver/CudaGraphConditional.h"
#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/Expression/ConvolutionKernelValidation.h"
#include "Utilities/Expression/ConvolutionWorkspacePolicy.h"
#include "Utilities/Expression/BatchedMatmulPlan.h"
#include "Utilities/Expression/EquationRunner.h"
#include "Utilities/Expression/ExpressionDTypeResolution.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/MatmulScalarKernel.h"
#include "Utilities/Expression/PackedLayerNormBackwardKernel.h"
#include "Utilities/Expression/ReduceMinMaxBackwardKernel.h"
#include "Utilities/Expression/SegmentedBroadcastKernel.h"
#include "Utilities/TensorOperations/Ragged/PaddedRaggedSequence.h"
#include "Utilities/TensorOperations/Ragged/RaggedConv1dWidthCapacity.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/CublasMatrixMultiply.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/RaggedMatmulCapacityBuckets.h"
#include "Utilities/TensorOperations/Copy/StridedCopy.h"
#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"

#include <cudnn_frontend.h>

#include <algorithm>
#ifdef THOR_DEBUG
#include <atomic>
#endif
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include "DeepLearning/Implementation/ThorError.h"

using namespace std;

namespace ThorImplementation {

namespace fe = cudnn_frontend;

namespace {
constexpr int64_t CUDNN_FRONTEND_CONV_X_UID = 7'100'001;
constexpr int64_t CUDNN_FRONTEND_CONV_W_UID = 7'100'002;
constexpr int64_t CUDNN_FRONTEND_CONV_Y_UID = 7'100'003;

#ifdef THOR_DEBUG
struct AtomicExpressionPhysicalExecutionProvenanceCounters {
    std::atomic<uint64_t> forward{0};
    std::atomic<uint64_t> backward_gradient{0};
};

struct AtomicExpressionTestExecutionCounters {
    AtomicExpressionPhysicalExecutionProvenanceCounters fused_kernel;
    AtomicExpressionPhysicalExecutionProvenanceCounters reduction;
    AtomicExpressionPhysicalExecutionProvenanceCounters matmul;
    AtomicExpressionPhysicalExecutionProvenanceCounters convolution;
    AtomicExpressionPhysicalExecutionProvenanceCounters rms_norm;
    AtomicExpressionPhysicalExecutionProvenanceCounters softmax;
};

AtomicExpressionTestExecutionCounters& expressionExecutionCountersStorage() {
    static AtomicExpressionTestExecutionCounters counters;
    return counters;
}

AtomicExpressionPhysicalExecutionProvenanceCounters& countersForKind(
    AtomicExpressionTestExecutionCounters& counters,
    detail::ExpressionPhysicalExecutionKind kind) {
    switch (kind) {
        case detail::ExpressionPhysicalExecutionKind::FusedKernel:
            return counters.fused_kernel;
        case detail::ExpressionPhysicalExecutionKind::Reduction:
            return counters.reduction;
        case detail::ExpressionPhysicalExecutionKind::Matmul:
            return counters.matmul;
        case detail::ExpressionPhysicalExecutionKind::Convolution:
            return counters.convolution;
        case detail::ExpressionPhysicalExecutionKind::RmsNorm:
            return counters.rms_norm;
        case detail::ExpressionPhysicalExecutionKind::Softmax:
            return counters.softmax;
    }
    throw std::runtime_error("Unknown Expression physical execution counter kind.");
}

void resetAtomicProvenanceCounters(AtomicExpressionPhysicalExecutionProvenanceCounters& counters) {
    counters.forward.store(0, std::memory_order_relaxed);
    counters.backward_gradient.store(0, std::memory_order_relaxed);
}

ExpressionPhysicalExecutionProvenanceCounters snapshotAtomicProvenanceCounters(
    const AtomicExpressionPhysicalExecutionProvenanceCounters& counters) {
    return ExpressionPhysicalExecutionProvenanceCounters{
        .forward = counters.forward.load(std::memory_order_relaxed),
        .backward_gradient = counters.backward_gradient.load(std::memory_order_relaxed),
    };
}
#endif

static uint64_t checkedFinalScanAxis(const std::vector<uint64_t>& dims, uint64_t encoded_axis) {
    if (dims.empty()) {
        throw std::runtime_error("Expression scan requires rank >= 1.");
    }
    const uint64_t final_axis = static_cast<uint64_t>(dims.size() - 1);
    const uint64_t axis = (encoded_axis == UINT64_MAX) ? final_axis : encoded_axis;
    if (axis >= dims.size()) {
        throw std::runtime_error("Expression scan axis is out of range for input rank.");
    }
    if (axis != final_axis) {
        throw std::runtime_error("Expression scan currently supports only the final contiguous axis.");
    }
    return axis;
}

static bool isArgScanOp(ScanOp op) { return op == ScanOp::ArgMin || op == ScanOp::ArgMax; }

static bool thorMatmulDiagnosticsEnabled() {
    const char* value = std::getenv("THOR_MATMUL_DIAGNOSTICS");
    return value != nullptr && value[0] != '\0' && std::string(value) != "0";
}

static bool thorMatmulDiagnosticsVerbose() {
    const char* value = std::getenv("THOR_MATMUL_DIAGNOSTICS");
    if (value == nullptr) {
        return false;
    }
    const std::string mode(value);
    return mode == "2" || mode == "verbose" || mode == "VERBOSE" || mode == "full" || mode == "FULL";
}

static bool thorConvolutionDiagnosticsEnabled() {
    const char* value = std::getenv("THOR_CONVOLUTION_DIAGNOSTICS");
    return value != nullptr && value[0] != '\0' && std::string(value) != "0";
}

// THOR_CONVOLUTION_DIAGNOSTICS: 1 prints each selection; 2 / verbose / full adds every candidate's score; 3 / trace
// also prints every convolution execution.
static bool thorConvolutionDiagnosticsTrace() {
    const char* value = std::getenv("THOR_CONVOLUTION_DIAGNOSTICS");
    if (value == nullptr) {
        return false;
    }
    const std::string mode(value);
    return mode == "3" || mode == "trace" || mode == "TRACE";
}

static bool thorConvolutionDiagnosticsVerbose() {
    const char* value = std::getenv("THOR_CONVOLUTION_DIAGNOSTICS");
    if (value == nullptr) {
        return false;
    }
    const std::string mode(value);
    return mode == "2" || mode == "verbose" || mode == "VERBOSE" || mode == "full" || mode == "FULL" ||
           thorConvolutionDiagnosticsTrace();
}

static const char* matmulExprOpName(ExprOp op) {
    switch (op) {
        case ExprOp::MATMUL:
            return "MATMUL";
        case ExprOp::GEMM:
            return "GEMM";
        default:
            return "OTHER";
    }
}

static const char* matmulEpilogueName(MatmulEpilogue epilogue) {
    switch (epilogue) {
        case MatmulEpilogue::Default:
            return "Default";
        case MatmulEpilogue::Relu:
            return "Relu";
        case MatmulEpilogue::Gelu:
            return "Gelu";
    }
    return "Unknown";
}

static const char* matmulBackwardEpilogueName(MatmulBackwardEpilogue epilogue) {
    switch (epilogue) {
        case MatmulBackwardEpilogue::Default:
            return "Default";
        case MatmulBackwardEpilogue::DRelu:
            return "DRelu";
        case MatmulBackwardEpilogue::DGelu:
            return "DGelu";
    }
    return "Unknown";
}

static bool shouldPrintStampedMatmulDiagnosticOnce(const std::string& key) {
    static std::mutex mutex;
    static std::unordered_set<std::string> printed;
    std::lock_guard<std::mutex> lock(mutex);
    return printed.insert(key).second;
}

static SegmentedScanMode segmentedScanModeFor(ScanMode mode) {
    return mode == ScanMode::Exclusive ? SegmentedScanMode::Exclusive : SegmentedScanMode::Inclusive;
}

static SegmentedScanDirection segmentedScanDirectionFor(bool reverse) {
    return reverse ? SegmentedScanDirection::Reverse : SegmentedScanDirection::Forward;
}

static int64_t checkedDim(const std::vector<uint64_t>& dims, size_t idx, const char* tensor_name) {
    if (idx >= dims.size()) {
        throw std::runtime_error(std::string("Attention tensor '") + tensor_name + "' must have rank 4.");
    }
    if (dims[idx] > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        throw std::runtime_error(std::string("Attention tensor '") + tensor_name + "' dimension exceeds int64_t range.");
    }
    return static_cast<int64_t>(dims[idx]);
}

struct AttentionTensorLogicalDims {
    int64_t batch = 0;
    int64_t heads = 0;
    int64_t sequence_length = 0;
    int64_t head_dim = 0;
};

static AttentionTensorLogicalDims logicalAttentionDims(const std::vector<uint64_t>& dims,
                                                       AttentionTensorLayout layout,
                                                       const char* tensor_name) {
    if (dims.size() != 4) {
        throw std::runtime_error(std::string("Thor attention expression tensor '") + tensor_name + "' must have rank 4.");
    }

    switch (layout) {
        case AttentionTensorLayout::BHSD:
            return {checkedDim(dims, 0, tensor_name),
                    checkedDim(dims, 1, tensor_name),
                    checkedDim(dims, 2, tensor_name),
                    checkedDim(dims, 3, tensor_name)};
        case AttentionTensorLayout::BSHD:
            return {checkedDim(dims, 0, tensor_name),
                    checkedDim(dims, 2, tensor_name),
                    checkedDim(dims, 1, tensor_name),
                    checkedDim(dims, 3, tensor_name)};
        default:
            throw std::runtime_error(std::string("Unsupported attention layout for tensor '") + tensor_name + "'.");
    }
}

static std::vector<uint64_t> cudnnSemanticStrides(const Tensor& tensor, AttentionTensorLayout layout, const char* tensor_name) {
    const std::vector<uint64_t> dims = tensor.getDimensions();
    const std::vector<uint64_t> strides = tensor.getStridesElements();
    if (dims.size() != 4 || strides.size() != 4) {
        throw std::runtime_error(std::string("Attention tensor '") + tensor_name + "' must have rank-4 strides.");
    }
    switch (layout) {
        case AttentionTensorLayout::BHSD:
            return {strides[0], strides[1], strides[2], strides[3]};
        case AttentionTensorLayout::BSHD:
            return {strides[0], strides[2], strides[1], strides[3]};
        default:
            throw std::runtime_error(std::string("Unsupported attention layout for tensor '") + tensor_name + "'.");
    }
}

static std::vector<int64_t> toInt64Strides(const std::vector<uint64_t>& strides, const char* tensor_name) {
    std::vector<int64_t> out;
    out.reserve(strides.size());
    for (uint64_t stride : strides) {
        if (stride > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            throw std::runtime_error(std::string("Attention tensor '") + tensor_name + "' stride exceeds int64_t range.");
        }
        out.push_back(static_cast<int64_t>(stride));
    }
    return out;
}

static AttentionTensorSpec attentionSpecForTensor(const Tensor& tensor, AttentionTensorLayout layout, const char* tensor_name) {
    const AttentionTensorLogicalDims dims = logicalAttentionDims(tensor.getDimensions(), layout, tensor_name);
    AttentionTensorSpec spec;
    spec.dimensions = {dims.batch, dims.heads, dims.sequence_length, dims.head_dim};
    spec.strides = toInt64Strides(cudnnSemanticStrides(tensor, layout, tensor_name), tensor_name);
    spec.dataType = tensor.getDataType();
    spec.ragged = false;
    return spec;
}

static AttentionTensorSpec packedRaggedAttentionSpecForTensor(const Tensor& tensor,
                                                              AttentionTensorLayout layout,
                                                              uint64_t batchSize,
                                                              uint64_t maxSequenceLength,
                                                              const char* tensor_name) {
    if (layout != AttentionTensorLayout::BSHD) {
        throw std::runtime_error(std::string("Canonical ragged attention tensor '") + tensor_name +
                                 "' requires BSHD/token-major layout.");
    }
    const std::vector<uint64_t> dims = tensor.getDimensions();
    if (dims.size() != 3 || batchSize == 0 || dims[0] == 0 || dims[1] == 0 || dims[2] == 0) {
        throw std::runtime_error(std::string("Canonical ragged attention tensor '") + tensor_name +
                                 "' must use packed [T,H,D] storage with a non-zero logical batch.");
    }
    // T is a whole-batch packed storage capacity. cuDNN's semantic S dimension
    // must remain the per-row S_max or it will schedule B times too many tiles.
    // Preserve the legacy fallback only for low-level packed callers that have
    // not supplied placement-time max_values_per_row metadata.
    const uint64_t semanticSequenceLength = maxSequenceLength != 0 ? maxSequenceLength : dims[0];
    if (semanticSequenceLength == 0 || semanticSequenceLength > dims[0]) {
        throw std::runtime_error(std::string("Canonical ragged attention tensor '") + tensor_name +
                                 "' has an invalid per-row max sequence length.");
    }
    if (batchSize > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
        dims[1] > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
        semanticSequenceLength > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
        dims[2] > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) ||
        dims[0] > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        throw std::runtime_error(std::string("Canonical ragged attention tensor '") + tensor_name +
                                 "' dimensions exceed int64_t range.");
    }
    const uint64_t elementsPerToken = dims[1] * dims[2];
    if (dims[1] != 0 && elementsPerToken / dims[1] != dims[2]) {
        throw std::runtime_error(std::string("Canonical ragged attention tensor '") + tensor_name +
                                 "' elements-per-token overflows uint64_t.");
    }
    if (semanticSequenceLength > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / elementsPerToken) {
        throw std::runtime_error(std::string("Canonical ragged attention tensor '") + tensor_name +
                                 "' semantic batch stride exceeds int64_t range.");
    }
    AttentionTensorSpec spec;
    spec.dimensions = {static_cast<int64_t>(batchSize),
                       static_cast<int64_t>(dims[1]),
                       static_cast<int64_t>(semanticSequenceLength),
                       static_cast<int64_t>(dims[2])};
    spec.strides = {static_cast<int64_t>(semanticSequenceLength * elementsPerToken),
                    static_cast<int64_t>(dims[2]),
                    static_cast<int64_t>(elementsPerToken),
                    1};
    spec.dataType = tensor.getDataType();
    spec.ragged = true;
    spec.raggedPackedTokenCapacity = static_cast<int64_t>(dims[0]);
    return spec;
}

// cuDNN attention operands must meet Thor's tensor contract: dense row-major storage and a
// 16-byte-aligned base. cuDNN reads and writes each operand through the strides it is given, and
// the backward graph describes dQ/dK/dV with the strides of q/k/v, so a strided view (for example
// q/k/v sliced out of one packed buffer) would make it write dense gradient buffers with the view's
// pitch, past their end. Views are therefore rejected at attention boundaries.
static void requireAttentionContractTensor(const Tensor& tensor, const char* stage, const char* operand) {
    if (!tensor.isInitialized()) {
        throw std::runtime_error(std::string(stage) + " operand " + operand + " is not initialized.");
    }
    if (!meetsCudnnTensorContract(tensor)) {
        throw std::runtime_error(std::string(stage) + " operand " + operand +
                                 " must be a dense, 16-byte-aligned tensor. Tensor views (such as q/k/v sliced out of one "
                                 "packed buffer) are not supported as attention operands; use separate Q/K/V tensors.");
    }
}

}  // namespace

SegmentedScanOp segmentedScanOpFor(ScanOp op) {
    switch (op) {
        case ScanOp::Sum:
            return SegmentedScanOp::Sum;
        case ScanOp::Max:
            return SegmentedScanOp::Max;
        case ScanOp::Min:
            return SegmentedScanOp::Min;
        case ScanOp::Product:
            return SegmentedScanOp::Product;
        case ScanOp::ArgMax:
            return SegmentedScanOp::ArgMax;
        case ScanOp::ArgMin:
            return SegmentedScanOp::ArgMin;
    }
    throw std::runtime_error("Unsupported Expression scan op.");
}

#ifdef THOR_DEBUG
void resetExpressionTestExecutionCounters() {
    AtomicExpressionTestExecutionCounters& counters = expressionExecutionCountersStorage();
    resetAtomicProvenanceCounters(counters.fused_kernel);
    resetAtomicProvenanceCounters(counters.reduction);
    resetAtomicProvenanceCounters(counters.matmul);
    resetAtomicProvenanceCounters(counters.convolution);
    resetAtomicProvenanceCounters(counters.rms_norm);
    resetAtomicProvenanceCounters(counters.softmax);
}

ExpressionTestExecutionCounters expressionTestExecutionCounters() {
    const AtomicExpressionTestExecutionCounters& counters = expressionExecutionCountersStorage();
    return ExpressionTestExecutionCounters{
        .fused_kernel = snapshotAtomicProvenanceCounters(counters.fused_kernel),
        .reduction = snapshotAtomicProvenanceCounters(counters.reduction),
        .matmul = snapshotAtomicProvenanceCounters(counters.matmul),
        .convolution = snapshotAtomicProvenanceCounters(counters.convolution),
        .rms_norm = snapshotAtomicProvenanceCounters(counters.rms_norm),
        .softmax = snapshotAtomicProvenanceCounters(counters.softmax),
    };
}

void detail::recordExpressionPhysicalExecutionForTests(ExpressionPhysicalExecutionKind kind,
                                                       ExpressionExecutionProvenance provenance) {
    AtomicExpressionPhysicalExecutionProvenanceCounters& counters =
        countersForKind(expressionExecutionCountersStorage(), kind);
    switch (provenance) {
        case ExpressionExecutionProvenance::Forward:
            counters.forward.fetch_add(1, std::memory_order_relaxed);
            return;
        case ExpressionExecutionProvenance::BackwardGradient:
            counters.backward_gradient.fetch_add(1, std::memory_order_relaxed);
            return;
    }
    throw std::runtime_error("Unknown Expression execution provenance.");
}
#endif

static void executeFrontendConvolutionGraph(const BuiltConvolution& built,
                                            const Stream& run_stream,
                                            std::unordered_map<int64_t, void*>& tensor_pack,
                                            const StageScratch& workspace,
                                            const char* op_name);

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

CudnnAttentionDescriptor CompiledAttention::descriptorFor(const Tensor& qTensor,
                                                          const Tensor& kTensor,
                                                          const Tensor& vTensor,
                                                          const Tensor& oTensor,
                                                          uint64_t raggedBatchSize) const {
    CudnnAttentionDescriptor descriptor;
    const bool queryPackedRagged = use_ragged_offsets && qTensor.getDimensions().size() == 3;
    const bool kvPackedRagged = use_ragged_offsets && kTensor.getDimensions().size() == 3;
    // The original Expression ragged-attention API keeps packed token payloads in
    // rank-4 [B,S,H,D] storage and uses the supplied row partitions to define the
    // logical sequence starts/lengths.  High-level mixed Attention, added later,
    // uses rank-3 [T,H,D] storage for the genuinely ragged domain and a synthetic
    // row partition for the dense rank-4 domain.  Therefore rank only disambiguates
    // dense vs ragged when at least one sequence domain is rank 3.  If both domains
    // are rank 4 and ragged offsets were explicitly supplied, preserve the legacy
    // Expression contract and mark both domains ragged.
    const bool legacyRank4FullyRagged = use_ragged_offsets && !queryPackedRagged && !kvPackedRagged;
    const bool queryRagged = queryPackedRagged || legacyRank4FullyRagged;
    const bool kvRagged = kvPackedRagged || legacyRank4FullyRagged;
    if (use_ragged_offsets) {
        if ((vTensor.getDimensions().size() == 3) != kvPackedRagged ||
            (oTensor.getDimensions().size() == 3) != queryPackedRagged) {
            throw std::runtime_error("Attention mixed ragged storage requires Q/O and K/V to agree within each sequence domain.");
        }
        descriptor.q = queryPackedRagged ? packedRaggedAttentionSpecForTensor(
                                               qTensor, q_layout, raggedBatchSize, ragged_query_max_sequence_length, "q")
                                         : attentionSpecForTensor(qTensor, q_layout, "q");
        descriptor.o = queryPackedRagged ? packedRaggedAttentionSpecForTensor(
                                               oTensor, o_layout, raggedBatchSize, ragged_query_max_sequence_length, "o")
                                         : attentionSpecForTensor(oTensor, o_layout, "o");
        descriptor.k = kvPackedRagged ? packedRaggedAttentionSpecForTensor(
                                               kTensor, k_layout, raggedBatchSize, ragged_kv_max_sequence_length, "k")
                                      : attentionSpecForTensor(kTensor, k_layout, "k");
        descriptor.v = kvPackedRagged ? packedRaggedAttentionSpecForTensor(
                                               vTensor, v_layout, raggedBatchSize, ragged_kv_max_sequence_length, "v")
                                      : attentionSpecForTensor(vTensor, v_layout, "v");
        descriptor.q.ragged = queryRagged;
        descriptor.o.ragged = queryRagged;
        descriptor.k.ragged = kvRagged;
        descriptor.v.ragged = kvRagged;
    } else {
        descriptor.q = attentionSpecForTensor(qTensor, q_layout, "q");
        descriptor.k = attentionSpecForTensor(kTensor, k_layout, "k");
        descriptor.v = attentionSpecForTensor(vTensor, v_layout, "v");
        descriptor.o = attentionSpecForTensor(oTensor, o_layout, "o");
    }
    descriptor.computeDataType = compute_dtype;
    descriptor.intermediateDataType = DataType::FP32;
    descriptor.attentionScale = attention_scale;
    descriptor.maskKind = mask_kind;
    descriptor.diagonalLeftBound = diagonal_left_bound;
    descriptor.diagonalRightBound = diagonal_right_bound;
    descriptor.useAlibiMask = use_alibi_mask;
    descriptor.useBias = use_bias;
    descriptor.usePaddingMask = use_padding_mask || use_ragged_offsets;
    descriptor.usePagedKvCache = use_paged_kv_cache;
    descriptor.pagedKv.maxSequenceLengthKv = paged_kv_max_sequence_length;
    descriptor.dropout.probability = dropout_probability;
    descriptor.dropout.usePhilox = true;
    descriptor.debugName = debug_name;
    descriptor.useFp8 = qTensor.getDataType() == DataType::FP8_E4M3 || qTensor.getDataType() == DataType::FP8_E5M2 ||
                        kTensor.getDataType() == DataType::FP8_E4M3 || kTensor.getDataType() == DataType::FP8_E5M2 ||
                        vTensor.getDataType() == DataType::FP8_E4M3 || vTensor.getDataType() == DataType::FP8_E5M2 ||
                        oTensor.getDataType() == DataType::FP8_E4M3 || oTensor.getDataType() == DataType::FP8_E5M2;
    descriptor.validateForward();
    return descriptor;
}

CudnnAttentionDescriptor CompiledAttentionBackward::descriptorFor(const Tensor& qTensor,
                                                                  const Tensor& kTensor,
                                                                  const Tensor& vTensor,
                                                                  const Tensor& oTensor,
                                                                  uint64_t raggedBatchSize) const {
    CudnnAttentionDescriptor descriptor;
    const bool queryPackedRagged = use_ragged_offsets && qTensor.getDimensions().size() == 3;
    const bool kvPackedRagged = use_ragged_offsets && kTensor.getDimensions().size() == 3;
    // The original Expression ragged-attention API keeps packed token payloads in
    // rank-4 [B,S,H,D] storage and uses the supplied row partitions to define the
    // logical sequence starts/lengths.  High-level mixed Attention, added later,
    // uses rank-3 [T,H,D] storage for the genuinely ragged domain and a synthetic
    // row partition for the dense rank-4 domain.  Therefore rank only disambiguates
    // dense vs ragged when at least one sequence domain is rank 3.  If both domains
    // are rank 4 and ragged offsets were explicitly supplied, preserve the legacy
    // Expression contract and mark both domains ragged.
    const bool legacyRank4FullyRagged = use_ragged_offsets && !queryPackedRagged && !kvPackedRagged;
    const bool queryRagged = queryPackedRagged || legacyRank4FullyRagged;
    const bool kvRagged = kvPackedRagged || legacyRank4FullyRagged;
    if (use_ragged_offsets) {
        if ((vTensor.getDimensions().size() == 3) != kvPackedRagged ||
            (oTensor.getDimensions().size() == 3) != queryPackedRagged) {
            throw std::runtime_error("Attention mixed ragged storage requires Q/O and K/V to agree within each sequence domain.");
        }
        descriptor.q = queryPackedRagged ? packedRaggedAttentionSpecForTensor(
                                               qTensor, q_layout, raggedBatchSize, ragged_query_max_sequence_length, "q")
                                         : attentionSpecForTensor(qTensor, q_layout, "q");
        descriptor.o = queryPackedRagged ? packedRaggedAttentionSpecForTensor(
                                               oTensor, o_layout, raggedBatchSize, ragged_query_max_sequence_length, "o")
                                         : attentionSpecForTensor(oTensor, o_layout, "o");
        descriptor.k = kvPackedRagged ? packedRaggedAttentionSpecForTensor(
                                               kTensor, k_layout, raggedBatchSize, ragged_kv_max_sequence_length, "k")
                                      : attentionSpecForTensor(kTensor, k_layout, "k");
        descriptor.v = kvPackedRagged ? packedRaggedAttentionSpecForTensor(
                                               vTensor, v_layout, raggedBatchSize, ragged_kv_max_sequence_length, "v")
                                      : attentionSpecForTensor(vTensor, v_layout, "v");
        descriptor.q.ragged = queryRagged;
        descriptor.o.ragged = queryRagged;
        descriptor.k.ragged = kvRagged;
        descriptor.v.ragged = kvRagged;
    } else {
        descriptor.q = attentionSpecForTensor(qTensor, q_layout, "q");
        descriptor.k = attentionSpecForTensor(kTensor, k_layout, "k");
        descriptor.v = attentionSpecForTensor(vTensor, v_layout, "v");
        descriptor.o = attentionSpecForTensor(oTensor, o_layout, "o");
    }
    descriptor.computeDataType = compute_dtype;
    descriptor.intermediateDataType = DataType::FP32;
    descriptor.attentionScale = attention_scale;
    descriptor.maskKind = mask_kind;
    descriptor.diagonalLeftBound = diagonal_left_bound;
    descriptor.diagonalRightBound = diagonal_right_bound;
    descriptor.useAlibiMask = use_alibi_mask;
    descriptor.useBias = use_bias;
    descriptor.usePaddingMask = use_padding_mask || use_ragged_offsets;
    descriptor.usePagedKvCache = use_paged_kv_cache;
    descriptor.pagedKv.maxSequenceLengthKv = paged_kv_max_sequence_length;
    descriptor.dropout.probability = dropout_probability;
    descriptor.dropout.usePhilox = true;
    descriptor.generateStats = true;
    descriptor.deterministicBackward = deterministic_backward;
    descriptor.debugName = debug_name;
    descriptor.useFp8 = qTensor.getDataType() == DataType::FP8_E4M3 || qTensor.getDataType() == DataType::FP8_E5M2 ||
                        kTensor.getDataType() == DataType::FP8_E4M3 || kTensor.getDataType() == DataType::FP8_E5M2 ||
                        vTensor.getDataType() == DataType::FP8_E4M3 || vTensor.getDataType() == DataType::FP8_E5M2 ||
                        oTensor.getDataType() == DataType::FP8_E4M3 || oTensor.getDataType() == DataType::FP8_E5M2;
    descriptor.validateBackward();
    return descriptor;
}

DataType CompiledAttentionBackward::outputDTypeFor(ExprOp op) const {
    switch (op) {
        case ExprOp::ATTENTION_BACKWARD_Q:
            return dQ_dtype;
        case ExprOp::ATTENTION_BACKWARD_K:
            return dK_dtype;
        case ExprOp::ATTENTION_BACKWARD_V:
            return dV_dtype;
        case ExprOp::ATTENTION_BACKWARD_BIAS:
            return dQ_dtype;
        default:
            throw std::runtime_error("CompiledAttentionBackward::outputDTypeFor expected an attention-backward output op.");
    }
}

namespace {

bool sameOptionalFloat(const std::optional<float>& lhs, const std::optional<float>& rhs) {
    if (lhs.has_value() != rhs.has_value()) {
        return false;
    }
    if (!lhs.has_value()) {
        return true;
    }
    return lhs.value() == rhs.value();
}

bool attentionConfigMatchesBackward(const CompiledAttention& forward, const CompiledAttentionBackward& backward, DataType output_dtype) {
    return forward.q_layout == backward.q_layout && forward.k_layout == backward.k_layout && forward.v_layout == backward.v_layout &&
           forward.o_layout == backward.o_layout && forward.mask_kind == backward.mask_kind &&
           forward.diagonal_left_bound == backward.diagonal_left_bound && forward.diagonal_right_bound == backward.diagonal_right_bound &&
           sameOptionalFloat(forward.attention_scale, backward.attention_scale) && forward.use_alibi_mask == backward.use_alibi_mask &&
           forward.use_bias == backward.use_bias && forward.use_padding_mask == backward.use_padding_mask &&
           forward.use_ragged_offsets == backward.use_ragged_offsets && forward.use_paged_kv_cache == backward.use_paged_kv_cache &&
           forward.paged_kv_max_sequence_length == backward.paged_kv_max_sequence_length &&
           forward.dropout_probability == backward.dropout_probability && forward.compute_dtype == backward.compute_dtype &&
           forward.output_dtype == output_dtype;
}

bool tensorMatches(const Tensor& lhs, const Tensor& rhs) {
    return lhs.isInitialized() && rhs.isInitialized() && lhs == rhs && lhs.getDimensions() == rhs.getDimensions() &&
           lhs.getDataType() == rhs.getDataType() && lhs.getPlacement() == rhs.getPlacement();
}

void ensureAttentionExecutionWorkspace(StageScratch& workspace,
                                       const TensorPlacement& placement,
                                       uint64_t required_bytes,
                                       std::string_view category,
                                       std::string_view detail) {
    workspace.ensureBytes(placement, required_bytes, category, detail);
}

std::string attentionWorkspaceDetail(const CudnnAttentionDescriptor& descriptor, bool ragged) {
    std::ostringstream detail;
    detail << "B=" << descriptor.batchSize()
           << " Hq=" << descriptor.queryHeads()
           << " Hkv=" << descriptor.keyValueHeads()
           << " Sq=" << descriptor.queryLength()
           << " Skv=" << descriptor.keyValueLength()
           << " Dqk=" << descriptor.qkHeadDim()
           << " Dv=" << descriptor.vHeadDim()
           << " ragged=" << (ragged ? "true" : "false")
           << " stats=" << (descriptor.generateStats ? "true" : "false");
    return detail.str();
}

uint64_t attentionRaggedBatchSize(bool use_ragged_offsets,
                                  const std::optional<Tensor>& q_ragged_offsets,
                                  const std::optional<Tensor>& kv_ragged_offsets,
                                  const char* operation_name) {
    if (!use_ragged_offsets) {
        return 0;
    }
    if (!q_ragged_offsets.has_value() || !kv_ragged_offsets.has_value()) {
        throw std::runtime_error(std::string(operation_name) + " requires canonical q/kv row partitions for ragged attention.");
    }
    const auto qOffsetDims = q_ragged_offsets->getDimensions();
    const auto kvOffsetDims = kv_ragged_offsets->getDimensions();
    if (qOffsetDims.size() != 1 || qOffsetDims != kvOffsetDims || qOffsetDims[0] < 2) {
        throw std::runtime_error(std::string(operation_name) + " ragged q/kv row partitions must both have shape [B+1].");
    }
    return qOffsetDims[0] - 1;
}

uint64_t attentionFlopCheckedMul(uint64_t lhs, uint64_t rhs, const char* where) {
    if (lhs != 0 && rhs > std::numeric_limits<uint64_t>::max() / lhs) {
        throw std::runtime_error(std::string("FLOP count overflow in ") + where + ".");
    }
    return lhs * rhs;
}

uint64_t attentionFlopCheckedAdd(uint64_t lhs, uint64_t rhs, const char* where) {
    if (rhs > std::numeric_limits<uint64_t>::max() - lhs) {
        throw std::runtime_error(std::string("FLOP count overflow in ") + where + ".");
    }
    return lhs + rhs;
}

uint64_t raggedFlopCheckedMul(uint64_t lhs, uint64_t rhs, const char* where) {
    if (lhs != 0 && rhs > std::numeric_limits<uint64_t>::max() / lhs) {
        throw std::runtime_error(std::string("FLOP count overflow in ") + where + ".");
    }
    return lhs * rhs;
}

uint64_t raggedFlopCheckedAdd(uint64_t lhs, uint64_t rhs, const char* where) {
    if (rhs > std::numeric_limits<uint64_t>::max() - lhs) {
        throw std::runtime_error(std::string("FLOP count overflow in ") + where + ".");
    }
    return lhs + rhs;
}

std::optional<uint64_t> runtimeRaggedActiveValueCount(const Tensor& carrier,
                                                       uint64_t batch_size,
                                                       uint64_t max_active_values,
                                                       uint64_t valid_example_count = 0) noexcept {
    try {
        if (batch_size == 0 || max_active_values == 0 || !RowPartitionRuntime::hasPublishedHostState(carrier)) {
            return std::nullopt;
        }
        const uint64_t valid_rows = valid_example_count == 0 ? batch_size : valid_example_count;
        if (valid_rows > batch_size) {
            return std::nullopt;
        }

        // The host publication is already authoritative and validated when it
        // is installed.  Read the cached scalar for a complete batch or the one
        // requested prefix boundary directly from the carrier.  Do not rebuild
        // RowPartitionRuntime here: that would copy/validate the whole offsets
        // vector on every telemetry query and turn accounting into O(batch).
        const std::optional<uint64_t> active_values =
            valid_rows == batch_size
                ? RowPartitionRuntime::getPublishedHostActiveValueCountIfAvailable(carrier)
                : RowPartitionRuntime::getPublishedHostOffsetIfAvailable(carrier, valid_rows);
        if (!active_values.has_value() || active_values.value() > max_active_values) {
            return std::nullopt;
        }
        return active_values;
    } catch (...) {
        // Logical-work accounting is best-effort telemetry and must never make
        // an otherwise valid submitted batch fail.
        return std::nullopt;
    }
}

std::optional<uint64_t> runtimePackedLogicalNumel(const Tensor& offsets,
                                                   uint64_t batch_size,
                                                   uint64_t packed_row_capacity,
                                                   const Tensor& values,
                                                   const char* where,
                                                   uint64_t valid_example_count = 0) {
    if (batch_size == 0 || packed_row_capacity == 0 || values.getTotalNumElements() % packed_row_capacity != 0) {
        return std::nullopt;
    }
    const std::optional<uint64_t> active_rows =
        runtimeRaggedActiveValueCount(offsets, batch_size, packed_row_capacity, valid_example_count);
    if (!active_rows.has_value()) {
        return std::nullopt;
    }
    const uint64_t elements_per_packed_row = values.getTotalNumElements() / packed_row_capacity;
    return raggedFlopCheckedMul(active_rows.value(), elements_per_packed_row, where);
}

uint64_t logicalTensorBytesForElements(uint64_t elements, DataType dtype, const char* where) {
    const float element_size = TensorDescriptor::getElementSizeInBytes(dtype);
    const uint64_t whole_element_size = static_cast<uint64_t>(element_size);
    if (whole_element_size == 0 || static_cast<float>(whole_element_size) != element_size) {
        throw std::runtime_error(std::string(where) + " requires a whole-byte logical tensor dtype.");
    }
    return raggedFlopCheckedMul(elements, whole_element_size, where);
}

uint64_t logicalTensorBytesForActiveElements(uint64_t active_elements, const Tensor& tensor, const char* where) {
    return logicalTensorBytesForElements(active_elements, tensor.getDataType(), where);
}

struct RuntimeLogicalAttentionGeometry {
    uint64_t batch_size = 0;
    uint64_t valid_rows = 0;
    uint64_t active_q_tokens = 0;
    uint64_t active_kv_tokens = 0;
    uint64_t score_pairs = 0;
    uint64_t query_heads = 0;
    uint64_t qk_head_dim = 0;
    uint64_t value_head_dim = 0;
};

uint64_t attentionLogicalTokenCapacity(const Tensor& tensor,
                                       AttentionTensorLayout layout,
                                       uint64_t batch_size,
                                       const char* tensor_name) {
    const std::vector<uint64_t> dims = tensor.getDimensions();
    if (dims.size() == 3) {
        if (dims[0] == 0 || dims[1] == 0 || dims[2] == 0) {
            throw std::runtime_error(std::string("Ragged attention tensor '") + tensor_name + "' has an invalid packed shape.");
        }
        return dims[0];
    }
    const AttentionTensorLogicalDims logical = logicalAttentionDims(dims, layout, tensor_name);
    if (logical.batch != static_cast<int64_t>(batch_size) || logical.sequence_length < 0) {
        throw std::runtime_error(std::string("Ragged attention tensor '") + tensor_name + "' batch does not match row partitions.");
    }
    return attentionFlopCheckedMul(
        batch_size, static_cast<uint64_t>(logical.sequence_length), "attentionLogicalTokenCapacity");
}

uint64_t attentionLogicalElementsPerToken(const Tensor& tensor,
                                          AttentionTensorLayout layout,
                                          uint64_t batch_size,
                                          const char* tensor_name) {
    const uint64_t token_capacity = attentionLogicalTokenCapacity(tensor, layout, batch_size, tensor_name);
    if (token_capacity == 0 || tensor.getTotalNumElements() % token_capacity != 0) {
        throw std::runtime_error(std::string("Ragged attention tensor '") + tensor_name +
                                 "' does not have an integral logical elements-per-token extent.");
    }
    return tensor.getTotalNumElements() / token_capacity;
}

std::optional<RuntimeLogicalAttentionGeometry> runtimeLogicalAttentionGeometry(
    const CompiledAttention& attention,
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const Tensor& output,
    const std::optional<Tensor>& q_ragged_offsets,
    const std::optional<Tensor>& kv_ragged_offsets,
    uint64_t valid_example_count) {
    if (!attention.use_ragged_offsets) {
        return std::nullopt;
    }
    const uint64_t batch_size = attentionRaggedBatchSize(
        true, q_ragged_offsets, kv_ragged_offsets, "runtimeLogicalAttentionGeometry");
    THOR_THROW_IF_FALSE(q_ragged_offsets.has_value());
    THOR_THROW_IF_FALSE(kv_ragged_offsets.has_value());

    const uint64_t valid_rows = valid_example_count == 0 ? batch_size : valid_example_count;
    if (valid_rows > batch_size) {
        return std::nullopt;
    }

    const uint64_t q_capacity = attentionLogicalTokenCapacity(q, attention.q_layout, batch_size, "q");
    const uint64_t k_capacity = attentionLogicalTokenCapacity(k, attention.k_layout, batch_size, "k");
    const uint64_t v_capacity = attentionLogicalTokenCapacity(v, attention.v_layout, batch_size, "v");
    const uint64_t o_capacity = attentionLogicalTokenCapacity(output, attention.o_layout, batch_size, "o");
    if (k_capacity != v_capacity || q_capacity != o_capacity) {
        return std::nullopt;
    }

    const std::optional<uint64_t> active_q_tokens = runtimeRaggedActiveValueCount(
        q_ragged_offsets.value(), batch_size, q_capacity, valid_example_count);
    const std::optional<uint64_t> active_kv_tokens = runtimeRaggedActiveValueCount(
        kv_ragged_offsets.value(), batch_size, k_capacity, valid_example_count);
    if (!active_q_tokens.has_value() || !active_kv_tokens.has_value()) {
        return std::nullopt;
    }

    const std::optional<uint64_t> logical_score_pairs =
        valid_rows == batch_size
            ? RowPartitionRuntime::getPublishedHostRowLengthProductSumIfAvailable(
                  q_ragged_offsets.value(), kv_ragged_offsets.value())
            : RowPartitionRuntime::getPublishedHostRowLengthProductSumForPrefixIfAvailable(
                  q_ragged_offsets.value(), kv_ragged_offsets.value(), valid_rows);
    if (!logical_score_pairs.has_value()) {
        return std::nullopt;
    }

    const std::vector<uint64_t> q_dims = q.getDimensions();
    const std::vector<uint64_t> out_dims = output.getDimensions();
    const bool query_packed = q_dims.size() == 3;
    const uint64_t query_heads = query_packed
        ? q_dims.at(1)
        : static_cast<uint64_t>(logicalAttentionDims(q_dims, attention.q_layout, "q").heads);
    const uint64_t qk_head_dim = query_packed
        ? q_dims.at(2)
        : static_cast<uint64_t>(logicalAttentionDims(q_dims, attention.q_layout, "q").head_dim);
    const uint64_t value_head_dim = query_packed
        ? out_dims.at(2)
        : static_cast<uint64_t>(logicalAttentionDims(out_dims, attention.o_layout, "o").head_dim);

    return RuntimeLogicalAttentionGeometry{
        .batch_size = batch_size,
        .valid_rows = valid_rows,
        .active_q_tokens = active_q_tokens.value(),
        .active_kv_tokens = active_kv_tokens.value(),
        .score_pairs = logical_score_pairs.value(),
        .query_heads = query_heads,
        .qk_head_dim = qk_head_dim,
        .value_head_dim = value_head_dim,
    };
}

std::optional<uint64_t> runtimeLogicalAttentionFlops(const CompiledAttention& attention,
                                                     const Tensor& q,
                                                     const Tensor& k,
                                                     const Tensor& v,
                                                     const Tensor& output,
                                                     const std::optional<Tensor>& q_ragged_offsets,
                                                     const std::optional<Tensor>& kv_ragged_offsets,
                                                     uint64_t valid_example_count = 0) {
    const std::optional<RuntimeLogicalAttentionGeometry> geometry = runtimeLogicalAttentionGeometry(
        attention, q, k, v, output, q_ragged_offsets, kv_ragged_offsets, valid_example_count);
    if (!geometry.has_value()) {
        return std::nullopt;
    }

    uint64_t scores = attentionFlopCheckedMul(
        geometry->score_pairs, geometry->query_heads, "runtimeLogicalAttentionFlops scores");
    uint64_t qk_flops = attentionFlopCheckedMul(
        attentionFlopCheckedMul(scores, geometry->qk_head_dim, "runtimeLogicalAttentionFlops qk"),
        2,
        "runtimeLogicalAttentionFlops qk");
    uint64_t pv_flops = attentionFlopCheckedMul(
        attentionFlopCheckedMul(scores, geometry->value_head_dim, "runtimeLogicalAttentionFlops pv"),
        2,
        "runtimeLogicalAttentionFlops pv");
    const uint64_t softmax_flops = attentionFlopCheckedMul(scores, 5, "runtimeLogicalAttentionFlops softmax");
    return attentionFlopCheckedAdd(
        attentionFlopCheckedAdd(qk_flops, pv_flops, "runtimeLogicalAttentionFlops total"),
        softmax_flops,
        "runtimeLogicalAttentionFlops total");
}


CompiledAttention logicalForwardAttentionView(const CompiledAttentionBackward& backward, DataType output_dtype) {
    CompiledAttention forward;
    forward.q_layout = backward.q_layout;
    forward.k_layout = backward.k_layout;
    forward.v_layout = backward.v_layout;
    forward.o_layout = backward.o_layout;
    forward.mask_kind = backward.mask_kind;
    forward.diagonal_left_bound = backward.diagonal_left_bound;
    forward.diagonal_right_bound = backward.diagonal_right_bound;
    forward.attention_scale = backward.attention_scale;
    forward.use_alibi_mask = backward.use_alibi_mask;
    forward.use_bias = backward.use_bias;
    forward.use_padding_mask = backward.use_padding_mask;
    forward.use_ragged_offsets = backward.use_ragged_offsets;
    forward.use_paged_kv_cache = backward.use_paged_kv_cache;
    forward.paged_kv_max_sequence_length = backward.paged_kv_max_sequence_length;
    forward.dropout_probability = backward.dropout_probability;
    forward.compute_dtype = backward.compute_dtype;
    forward.output_dtype = output_dtype;
    forward.debug_name = backward.debug_name;
    return forward;
}
std::optional<uint64_t> runtimeLogicalAttentionBytes(
    const CompiledAttention& attention,
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const std::optional<Tensor>& bias,
    const std::optional<Tensor>& q_ragged_offsets,
    const std::optional<Tensor>& kv_ragged_offsets,
    const std::optional<Tensor>& descale_q,
    const std::optional<Tensor>& descale_k,
    const std::optional<Tensor>& descale_v,
    const std::optional<Tensor>& descale_s,
    const std::optional<Tensor>& scale_s,
    const std::optional<Tensor>& scale_o,
    const std::optional<Tensor>& amax_s,
    const std::optional<Tensor>& amax_o,
    const Tensor& output,
    uint64_t valid_example_count) {
    const std::optional<RuntimeLogicalAttentionGeometry> geometry = runtimeLogicalAttentionGeometry(
        attention, q, k, v, output, q_ragged_offsets, kv_ragged_offsets, valid_example_count);
    if (!geometry.has_value()) {
        return std::nullopt;
    }

    const uint64_t q_elements = raggedFlopCheckedMul(
        geometry->active_q_tokens,
        attentionLogicalElementsPerToken(q, attention.q_layout, geometry->batch_size, "q"),
        "runtimeLogicalAttentionBytes q elements");
    const uint64_t k_elements = raggedFlopCheckedMul(
        geometry->active_kv_tokens,
        attentionLogicalElementsPerToken(k, attention.k_layout, geometry->batch_size, "k"),
        "runtimeLogicalAttentionBytes k elements");
    const uint64_t v_elements = raggedFlopCheckedMul(
        geometry->active_kv_tokens,
        attentionLogicalElementsPerToken(v, attention.v_layout, geometry->batch_size, "v"),
        "runtimeLogicalAttentionBytes v elements");
    const uint64_t o_elements = raggedFlopCheckedMul(
        geometry->active_q_tokens,
        attentionLogicalElementsPerToken(output, attention.o_layout, geometry->batch_size, "o"),
        "runtimeLogicalAttentionBytes o elements");

    uint64_t bytes = logicalTensorBytesForActiveElements(q_elements, q, "runtimeLogicalAttentionBytes q");
    bytes = raggedFlopCheckedAdd(
        bytes, logicalTensorBytesForActiveElements(k_elements, k, "runtimeLogicalAttentionBytes k"),
        "runtimeLogicalAttentionBytes k");
    bytes = raggedFlopCheckedAdd(
        bytes, logicalTensorBytesForActiveElements(v_elements, v, "runtimeLogicalAttentionBytes v"),
        "runtimeLogicalAttentionBytes v");
    bytes = raggedFlopCheckedAdd(
        bytes, logicalTensorBytesForActiveElements(o_elements, output, "runtimeLogicalAttentionBytes o"),
        "runtimeLogicalAttentionBytes o");

    // Additive bias is an authored dense score-space tensor. Match the existing
    // fixed-shape LWA-3B contract by charging its distinct stored payload once;
    // batch/head/sequence broadcasting does not multiply logical tensor bytes.
    if (attention.use_bias) {
        if (!bias.has_value()) {
            return std::nullopt;
        }
        if (geometry->score_pairs != 0) {
            bytes = raggedFlopCheckedAdd(bytes, bias->getArraySizeInBytes(), "runtimeLogicalAttentionBytes bias");
        }
    }

    // FP8 scale/descale/amax tensors are numerical model operands/results, not
    // structural metadata. Preserve LWA-3B's authored-tensor accounting for
    // them while offsets, sequence metadata, RNG carriers and workspace remain
    // excluded.
    if (attention.use_fp8_forward_scaling) {
        const std::optional<Tensor>* fp8_tensors[] = {
            &descale_q, &descale_k, &descale_v, &descale_s, &scale_s, &scale_o, &amax_s, &amax_o};
        for (const std::optional<Tensor>* tensor : fp8_tensors) {
            if (!tensor->has_value()) {
                return std::nullopt;
            }
            if (geometry->active_q_tokens != 0 || geometry->active_kv_tokens != 0) {
                bytes = raggedFlopCheckedAdd(
                    bytes, tensor->value().getArraySizeInBytes(), "runtimeLogicalAttentionBytes fp8 side tensor");
            }
        }
    }
    return bytes;
}

}  // namespace

void StampedAttention::run() { runOn(stream); }

std::optional<uint64_t> StampedAttention::runtimeLogicalFlopCount(uint64_t valid_example_count) const {
    try {
        if (!compiled_attention) {
            return std::nullopt;
        }
        return runtimeLogicalAttentionFlops(
            *compiled_attention, q, k, v, output, q_ragged_offsets, kv_ragged_offsets, valid_example_count);
    } catch (...) {
        return std::nullopt;
    }
}

std::optional<uint64_t> StampedAttention::runtimeLogicalByteCount(uint64_t valid_example_count) const noexcept {
    try {
        if (!compiled_attention) {
            return std::nullopt;
        }
        return runtimeLogicalAttentionBytes(*compiled_attention,
                                            q,
                                            k,
                                            v,
                                            bias,
                                            q_ragged_offsets,
                                            kv_ragged_offsets,
                                            descale_q,
                                            descale_k,
                                            descale_v,
                                            descale_s,
                                            scale_s,
                                            scale_o,
                                            amax_s,
                                            amax_o,
                                            output,
                                            valid_example_count);
    } catch (...) {
        return std::nullopt;
    }
}

void StampedAttention::runOn(Stream& run_stream) const {
    if (!compiled_attention) {
        throw std::runtime_error("StampedAttention::runOn called with null compiled attention payload.");
    }

    uint64_t raggedBatchSize = 0;
    if (compiled_attention->use_ragged_offsets) {
        if (!q_ragged_offsets.has_value() || !kv_ragged_offsets.has_value()) {
            throw std::runtime_error("StampedAttention requires canonical q/kv row partitions for ragged attention.");
        }
        const auto qOffsetDims = q_ragged_offsets->getDimensions();
        const auto kvOffsetDims = kv_ragged_offsets->getDimensions();
        if (qOffsetDims.size() != 1 || qOffsetDims.size() != kvOffsetDims.size() || qOffsetDims != kvOffsetDims || qOffsetDims[0] < 2) {
            throw std::runtime_error("StampedAttention ragged q/kv row partitions must both have shape [B+1].");
        }
        raggedBatchSize = qOffsetDims[0] - 1;
    }
    CudnnAttentionDescriptor descriptor = compiled_attention->descriptorFor(q, k, v, output, raggedBatchSize);
    // The descriptor describes each tensor's layout (BSHD as permuted BHSD strides); the tensors go to cuDNN as they are.
    CudnnAttentionForwardArgs args{.q = q, .k = k, .v = v, .o = output};
    if (compiled_attention->use_bias) {
        if (!bias.has_value()) {
            throw std::runtime_error("StampedAttention requires an additive bias tensor but none was provided.");
        }
        args.bias = bias.value();
    }
    if (compiled_attention->use_padding_mask) {
        if (!seq_len_q.has_value() || !seq_len_kv.has_value()) {
            throw std::runtime_error("StampedAttention requires q/kv sequence length tensors for padding-mask attention.");
        }
        args.seqLenQ = seq_len_q.value();
        args.seqLenKv = seq_len_kv.value();
    }
    if (compiled_attention->use_ragged_offsets) {
        if (!q_ragged_offsets.has_value() || !kv_ragged_offsets.has_value() || !ragged_scratch.has_value()) {
            throw std::runtime_error("StampedAttention requires canonical q/kv row partitions and ragged metadata scratch.");
        }
        args.qRowPartitionOffsets = q_ragged_offsets.value();
        args.kvRowPartitionOffsets = kv_ragged_offsets.value();
        args.raggedScratch = ragged_scratch.value();
    }
    if (compiled_attention->use_paged_kv_cache) {
        if (!page_table_k.has_value() || !page_table_v.has_value()) {
            throw std::runtime_error("StampedAttention requires K/V page-table tensors for paged KV attention.");
        }
        args.pageTableK = page_table_k.value();
        args.pageTableV = page_table_v.value();
    }
    if (compiled_attention->dropout_probability > 0.0f) {
        if (!dropout_seed.has_value() || !dropout_offset.has_value()) {
            throw std::runtime_error("StampedAttention requires dropout seed/offset tensors for attention dropout.");
        }
        args.dropoutSeed = dropout_seed.value();
        args.dropoutOffset = dropout_offset.value();
    }
    if (compiled_attention->use_fp8_forward_scaling) {
        if (!descale_q.has_value() || !descale_k.has_value() || !descale_v.has_value() || !descale_s.has_value() || !scale_s.has_value() ||
            !scale_o.has_value() || !amax_s.has_value() || !amax_o.has_value()) {
            throw std::runtime_error("StampedAttention requires all FP8 scale/descale/amax tensors for FP8 attention forward.");
        }
        args.descaleQ = descale_q.value();
        args.descaleK = descale_k.value();
        args.descaleV = descale_v.value();
        args.descaleS = descale_s.value();
        args.scaleS = scale_s.value();
        args.scaleO = scale_o.value();
        args.amaxS = amax_s.value();
        args.amaxO = amax_o.value();
    }

    if (forward_state && forward_state->retain_for_backward) {
        if (!forward_state->stats.isInitialized()) {
            throw std::runtime_error("StampedAttention retained-forward state was requested without an allocated stats tensor.");
        }
        descriptor.generateStats = true;
        args.stats = forward_state->stats;
        forward_state->has_valid_stats = false;
    }

    if (!forward_plan.has_value()) {
        throw std::runtime_error("StampedAttention has no prepared local cuDNN forward executable plan.");
    }
    std::optional<Tensor> workspace_tensor = workspace.tensorFor(run_stream, "Attention forward");
    CudnnScaledDotProductAttention::instance().forward(forward_plan.value(), args, workspace_tensor, run_stream);

    if (forward_state && forward_state->retain_for_backward) {
        forward_state->output = output;
        forward_state->has_valid_stats = true;
    }
}

bool StampedAttention::canProvideForwardStateFor(const CompiledAttentionBackward& backward,
                                                 const Tensor& q_tensor,
                                                 const Tensor& k_tensor,
                                                 const Tensor& v_tensor,
                                                 const std::optional<Tensor>& bias_tensor,
                                                 const std::optional<Tensor>& seq_len_q_tensor,
                                                 const std::optional<Tensor>& seq_len_kv_tensor,
                                                 const std::optional<Tensor>& q_ragged_offsets_tensor,
                                                 const std::optional<Tensor>& kv_ragged_offsets_tensor,
                                                 const std::optional<Tensor>& dropout_seed_tensor,
                                                 const std::optional<Tensor>& dropout_offset_tensor,
                                                 const Tensor& dO_tensor) const {
    if (!compiled_attention || !forward_state) {
        return false;
    }
    if (!tensorMatches(q, q_tensor) || !tensorMatches(k, k_tensor) || !tensorMatches(v, v_tensor)) {
        return false;
    }
    if (compiled_attention->use_bias) {
        if (!bias.has_value() || !bias_tensor.has_value() || !tensorMatches(bias.value(), bias_tensor.value())) {
            return false;
        }
    }
    if (compiled_attention->use_padding_mask) {
        if (!seq_len_q.has_value() || !seq_len_kv.has_value() || !seq_len_q_tensor.has_value() || !seq_len_kv_tensor.has_value() ||
            !tensorMatches(seq_len_q.value(), seq_len_q_tensor.value()) || !tensorMatches(seq_len_kv.value(), seq_len_kv_tensor.value())) {
            return false;
        }
    }
    if (compiled_attention->use_ragged_offsets) {
        if (!q_ragged_offsets.has_value() || !kv_ragged_offsets.has_value() || !q_ragged_offsets_tensor.has_value() ||
            !kv_ragged_offsets_tensor.has_value() || !tensorMatches(q_ragged_offsets.value(), q_ragged_offsets_tensor.value()) ||
            !tensorMatches(kv_ragged_offsets.value(), kv_ragged_offsets_tensor.value())) {
            return false;
        }
    }
    if (compiled_attention->dropout_probability > 0.0f) {
        if (!dropout_seed.has_value() || !dropout_offset.has_value() || !dropout_seed_tensor.has_value() ||
            !dropout_offset_tensor.has_value() || !tensorMatches(dropout_seed.value(), dropout_seed_tensor.value()) ||
            !tensorMatches(dropout_offset.value(), dropout_offset_tensor.value())) {
            return false;
        }
    }
    if (output.getDimensions() != dO_tensor.getDimensions() || output.getDataType() != dO_tensor.getDataType() ||
        output.getPlacement() != dO_tensor.getPlacement()) {
        return false;
    }
    return attentionConfigMatchesBackward(*compiled_attention, backward, dO_tensor.getDataType());
}

StampedAttention::StampedAttention(std::shared_ptr<CompiledAttention> compiled,
                                   const Tensor& q,
                                   const Tensor& k,
                                   const Tensor& v,
                                   const std::optional<Tensor>& bias,
                                   const std::optional<Tensor>& seq_len_q,
                                   const std::optional<Tensor>& seq_len_kv,
                                   const std::optional<Tensor>& q_ragged_offsets,
                                   const std::optional<Tensor>& kv_ragged_offsets,
                                   const std::optional<CudnnRaggedAttentionScratch>& ragged_scratch,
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
                                   const Tensor& output,
                                   const Stream& stream,
                                   std::shared_ptr<AttentionForwardState> forward_state)
    : compiled_attention(std::move(compiled)),
      q(q),
      k(k),
      v(v),
      bias(bias),
      seq_len_q(seq_len_q),
      seq_len_kv(seq_len_kv),
      q_ragged_offsets(q_ragged_offsets),
      kv_ragged_offsets(kv_ragged_offsets),
      ragged_scratch(ragged_scratch),
      page_table_k(page_table_k),
      page_table_v(page_table_v),
      dropout_seed(dropout_seed),
      dropout_offset(dropout_offset),
      descale_q(descale_q),
      descale_k(descale_k),
      descale_v(descale_v),
      descale_s(descale_s),
      scale_s(scale_s),
      scale_o(scale_o),
      amax_s(amax_s),
      amax_o(amax_o),
      output(output),
      stream(stream),
      forward_state(forward_state ? std::move(forward_state) : std::make_shared<AttentionForwardState>()) {
    if (!compiled_attention) {
        throw std::runtime_error("StampedAttention requires a compiled attention payload.");
    }
    requireAttentionContractTensor(q, "Attention", "q");
    requireAttentionContractTensor(k, "Attention", "k");
    requireAttentionContractTensor(v, "Attention", "v");
    requireAttentionContractTensor(output, "Attention", "output");
    if (dropout_seed.has_value()) requireAttentionContractTensor(dropout_seed.value(), "Attention", "dropout seed");
    if (dropout_offset.has_value()) requireAttentionContractTensor(dropout_offset.value(), "Attention", "dropout offset");
    if (compiled_attention->use_ragged_offsets && q_ragged_offsets.has_value() && kv_ragged_offsets.has_value()) {
        RowPartitionRuntime::registerLogicalWorkRowPartitionPair(
            q_ragged_offsets.value(), kv_ragged_offsets.value());
    }
    const uint64_t raggedBatchSize = attentionRaggedBatchSize(
        compiled_attention->use_ragged_offsets, q_ragged_offsets, kv_ragged_offsets, "StampedAttention");
    if (this->forward_state->retain_for_backward) {
        retainForwardStateForBackward();
    } else {
        const CudnnAttentionDescriptor descriptor = compiled_attention->descriptorFor(q, k, v, output, raggedBatchSize);
        CudnnAttentionForwardArgs workspaceArgs{.q = q, .k = k, .v = v, .o = output};
        workspaceArgs.bias = bias;
        forward_plan.emplace(
            CudnnScaledDotProductAttention::instance().prepareForward(descriptor, workspaceArgs, stream));
        ensureAttentionExecutionWorkspace(workspace,
                                          output.getPlacement(),
                                          forward_plan->workspaceBytes(),
                                          "attention_forward",
                                          attentionWorkspaceDetail(descriptor, compiled_attention->use_ragged_offsets));
    }
}

void StampedAttention::retainForwardStateForBackward() {
    if (!compiled_attention || !forward_state) {
        throw std::runtime_error("StampedAttention cannot retain forward state without compiled attention state.");
    }
    const uint64_t raggedBatchSize = attentionRaggedBatchSize(
        compiled_attention->use_ragged_offsets, q_ragged_offsets, kv_ragged_offsets, "StampedAttention");
    CudnnAttentionDescriptor descriptor = compiled_attention->descriptorFor(q, k, v, output, raggedBatchSize);
    descriptor.generateStats = true;
    CudnnAttentionForwardArgs workspaceArgs{.q = q, .k = k, .v = v, .o = output};
    workspaceArgs.bias = bias;
    forward_plan.emplace(
        CudnnScaledDotProductAttention::instance().prepareForward(descriptor, workspaceArgs, stream));
    ensureAttentionExecutionWorkspace(workspace,
                                      output.getPlacement(),
                                      forward_plan->workspaceBytes(),
                                      "attention_forward",
                                      attentionWorkspaceDetail(descriptor, compiled_attention->use_ragged_offsets));

    if (!forward_state->retain_for_backward) {
        forward_state->has_valid_stats = false;
    }
    // The physical O tensor is allocated while stamping. Record its exact handle
    // now so downstream native Attention backward stamping can bind it without
    // replaying the forward graph. has_valid_stats remains false until runOn()
    // actually executes this forward for a batch.
    forward_state->output = output;
    forward_state->retain_for_backward = true;
    if (!forward_state->stats.isInitialized()) {
        ScopedGpuAllocationContext allocation_context(
            "attention_forward_stats: " + attentionWorkspaceDetail(descriptor, compiled_attention->use_ragged_offsets));
        forward_state->stats = Tensor(
            output.getPlacement(),
            TensorDescriptor(DataType::FP32,
                             {static_cast<uint64_t>(descriptor.batchSize()),
                              static_cast<uint64_t>(descriptor.queryHeads()),
                              static_cast<uint64_t>(descriptor.queryLength()),
                              1}));
    }
}

void StampedAttentionBackward::run() { runOn(stream); }

std::optional<uint64_t> StampedAttentionBackward::runtimePhysicalFlopCount() const {
    try {
        if (!compiled_attention_backward) {
            return std::nullopt;
        }
        const CompiledAttention forward =
            logicalForwardAttentionView(*compiled_attention_backward, dO.getDataType());

        const std::optional<uint64_t> forward_flops = runtimeLogicalAttentionFlops(
            forward, q, k, v, dO, q_ragged_offsets, kv_ragged_offsets);
        if (!forward_flops.has_value()) {
            return std::nullopt;
        }
        return attentionFlopCheckedMul(
            forward_flops.value(), 4, "StampedAttentionBackward::runtimePhysicalFlopCount");
    } catch (...) {
        return std::nullopt;
    }
}

std::optional<uint64_t> StampedAttentionBackward::runtimeLogicalFlopCount(uint64_t valid_example_count) const {
    try {
        if (!compiled_attention_backward || !compiled_attention_backward->use_ragged_offsets) {
            return std::nullopt;
        }

        const CompiledAttention forward =
            logicalForwardAttentionView(*compiled_attention_backward, dO.getDataType());

        const std::optional<RuntimeLogicalAttentionGeometry> geometry = runtimeLogicalAttentionGeometry(
            forward, q, k, v, dO, q_ragged_offsets, kv_ragged_offsets, valid_example_count);
        if (!geometry.has_value()) {
            return std::nullopt;
        }

        const uint64_t scores = attentionFlopCheckedMul(
            geometry->score_pairs, geometry->query_heads, "StampedAttentionBackward::runtimeLogicalFlopCount scores");
        const bool needs_score_gradient = compiled_attention_backward->logical_produces_dq ||
                                          compiled_attention_backward->logical_produces_dk ||
                                          compiled_attention_backward->logical_produces_dbias;
        uint64_t flops = 0;
        if (needs_score_gradient) {
            // Reverse-mode score gradient: dP=dO*V^T followed by the softmax/
            // mask/scale backward. This work is shared by dQ, dK and dBias and
            // therefore counts once regardless of how many of those routes are
            // authored.
            const uint64_t dp_flops = attentionFlopCheckedMul(
                attentionFlopCheckedMul(
                    scores, geometry->value_head_dim, "StampedAttentionBackward::runtimeLogicalFlopCount dP"),
                2,
                "StampedAttentionBackward::runtimeLogicalFlopCount dP");
            const uint64_t softmax_backward_flops = attentionFlopCheckedMul(
                scores, 5, "StampedAttentionBackward::runtimeLogicalFlopCount softmax backward");
            flops = attentionFlopCheckedAdd(
                dp_flops, softmax_backward_flops, "StampedAttentionBackward::runtimeLogicalFlopCount score gradient");
        }
        if (compiled_attention_backward->logical_produces_dq) {
            const uint64_t dq_flops = attentionFlopCheckedMul(
                attentionFlopCheckedMul(
                    scores, geometry->qk_head_dim, "StampedAttentionBackward::runtimeLogicalFlopCount dQ"),
                2,
                "StampedAttentionBackward::runtimeLogicalFlopCount dQ");
            flops = attentionFlopCheckedAdd(flops, dq_flops, "StampedAttentionBackward::runtimeLogicalFlopCount total dQ");
        }
        if (compiled_attention_backward->logical_produces_dk) {
            const uint64_t dk_flops = attentionFlopCheckedMul(
                attentionFlopCheckedMul(
                    scores, geometry->qk_head_dim, "StampedAttentionBackward::runtimeLogicalFlopCount dK"),
                2,
                "StampedAttentionBackward::runtimeLogicalFlopCount dK");
            flops = attentionFlopCheckedAdd(flops, dk_flops, "StampedAttentionBackward::runtimeLogicalFlopCount total dK");
        }
        if (compiled_attention_backward->logical_produces_dv) {
            const uint64_t dv_flops = attentionFlopCheckedMul(
                attentionFlopCheckedMul(
                    scores, geometry->value_head_dim, "StampedAttentionBackward::runtimeLogicalFlopCount dV"),
                2,
                "StampedAttentionBackward::runtimeLogicalFlopCount dV");
            flops = attentionFlopCheckedAdd(flops, dv_flops, "StampedAttentionBackward::runtimeLogicalFlopCount total dV");
        }
        return flops;
    } catch (...) {
        return std::nullopt;
    }
}

std::optional<uint64_t> StampedAttentionBackward::runtimeLogicalByteCount(uint64_t valid_example_count) const noexcept {
    try {
        if (!compiled_attention_backward || !compiled_attention_backward->use_ragged_offsets) {
            return std::nullopt;
        }

        const CompiledAttention forward =
            logicalForwardAttentionView(*compiled_attention_backward, dO.getDataType());

        const std::optional<RuntimeLogicalAttentionGeometry> geometry = runtimeLogicalAttentionGeometry(
            forward, q, k, v, dO, q_ragged_offsets, kv_ragged_offsets, valid_example_count);
        if (!geometry.has_value()) {
            return std::nullopt;
        }

        const uint64_t q_elements = raggedFlopCheckedMul(
            geometry->active_q_tokens,
            attentionLogicalElementsPerToken(q, forward.q_layout, geometry->batch_size, "q"),
            "StampedAttentionBackward::runtimeLogicalByteCount q elements");
        const uint64_t k_elements = raggedFlopCheckedMul(
            geometry->active_kv_tokens,
            attentionLogicalElementsPerToken(k, forward.k_layout, geometry->batch_size, "k"),
            "StampedAttentionBackward::runtimeLogicalByteCount k elements");
        const uint64_t v_elements = raggedFlopCheckedMul(
            geometry->active_kv_tokens,
            attentionLogicalElementsPerToken(v, forward.v_layout, geometry->batch_size, "v"),
            "StampedAttentionBackward::runtimeLogicalByteCount v elements");
        const uint64_t do_elements = raggedFlopCheckedMul(
            geometry->active_q_tokens,
            attentionLogicalElementsPerToken(dO, forward.o_layout, geometry->batch_size, "dO"),
            "StampedAttentionBackward::runtimeLogicalByteCount dO elements");

        uint64_t bytes = logicalTensorBytesForActiveElements(q_elements, q, "StampedAttentionBackward::runtimeLogicalByteCount q");
        bytes = raggedFlopCheckedAdd(
            bytes,
            logicalTensorBytesForActiveElements(k_elements, k, "StampedAttentionBackward::runtimeLogicalByteCount k"),
            "StampedAttentionBackward::runtimeLogicalByteCount k");
        bytes = raggedFlopCheckedAdd(
            bytes,
            logicalTensorBytesForActiveElements(v_elements, v, "StampedAttentionBackward::runtimeLogicalByteCount v"),
            "StampedAttentionBackward::runtimeLogicalByteCount v");
        bytes = raggedFlopCheckedAdd(
            bytes,
            logicalTensorBytesForActiveElements(do_elements, dO, "StampedAttentionBackward::runtimeLogicalByteCount dO"),
            "StampedAttentionBackward::runtimeLogicalByteCount dO");

        if (compiled_attention_backward->use_bias) {
            if (!bias.has_value()) {
                return std::nullopt;
            }
            if (geometry->score_pairs != 0) {
                bytes = raggedFlopCheckedAdd(
                    bytes, bias->getArraySizeInBytes(), "StampedAttentionBackward::runtimeLogicalByteCount bias");
            }
        }

        if (compiled_attention_backward->logical_produces_dq) {
            bytes = raggedFlopCheckedAdd(
                bytes,
                logicalTensorBytesForActiveElements(q_elements, dQ, "StampedAttentionBackward::runtimeLogicalByteCount dQ"),
                "StampedAttentionBackward::runtimeLogicalByteCount dQ");
        }
        if (compiled_attention_backward->logical_produces_dk) {
            bytes = raggedFlopCheckedAdd(
                bytes,
                logicalTensorBytesForActiveElements(k_elements, dK, "StampedAttentionBackward::runtimeLogicalByteCount dK"),
                "StampedAttentionBackward::runtimeLogicalByteCount dK");
        }
        if (compiled_attention_backward->logical_produces_dv) {
            bytes = raggedFlopCheckedAdd(
                bytes,
                logicalTensorBytesForActiveElements(v_elements, dV, "StampedAttentionBackward::runtimeLogicalByteCount dV"),
                "StampedAttentionBackward::runtimeLogicalByteCount dV");
        }
        if (compiled_attention_backward->logical_produces_dbias) {
            if (!dBiasScratch.has_value()) {
                return std::nullopt;
            }
            if (geometry->score_pairs != 0) {
                uint64_t dbias_bytes = dBiasScratch->getArraySizeInBytes();
                const std::vector<uint64_t> dbias_dims = dBiasScratch->getDimensions();
                if (!dbias_dims.empty() && dbias_dims.front() == geometry->batch_size && geometry->valid_rows < geometry->batch_size) {
                    if (dbias_bytes % geometry->batch_size != 0) {
                        return std::nullopt;
                    }
                    dbias_bytes = raggedFlopCheckedMul(
                        dbias_bytes / geometry->batch_size,
                        geometry->valid_rows,
                        "StampedAttentionBackward::runtimeLogicalByteCount dBias prefix");
                }
                bytes = raggedFlopCheckedAdd(bytes, dbias_bytes, "StampedAttentionBackward::runtimeLogicalByteCount dBias");
            }
        }
        return bytes;
    } catch (...) {
        return std::nullopt;
    }
}

bool StampedAttentionBackward::tryLinkForwardStateFrom(const std::shared_ptr<StampedAttention>& forward) {
    if (forward == nullptr || !compiled_attention_backward) {
        return false;
    }
    if (!forward->canProvideForwardStateFor(*compiled_attention_backward,
                                            q,
                                            k,
                                            v,
                                            bias,
                                            seq_len_q,
                                            seq_len_kv,
                                            q_ragged_offsets,
                                            kv_ragged_offsets,
                                            dropout_seed,
                                            dropout_offset,
                                            dO)) {
        return false;
    }

    forward->retainForwardStateForBackward();
    std::shared_ptr<AttentionForwardState> candidate = forward->getForwardState();
    if (candidate == nullptr || !candidate->retain_for_backward || !candidate->stats.isInitialized() ||
        !(candidate->output == forward->getOutputTensor())) {
        throw std::runtime_error("Attention forward provider failed to retain complete state for linked backward execution.");
    }

    saved_forward_state = std::move(candidate);
    // oScratch/stats are stamping-only descriptor tensors when a backward is
    // constructed before its cross-plan forward-state link is installed.  They
    // are never valid runtime substitutes for the real forward activation/state.
    // Drop them as soon as the required provider has been established.
    oScratch = Tensor();
    stats = Tensor();
    return true;
}

void StampedAttentionBackward::runOn(Stream& run_stream) const {
    if (!compiled_attention_backward) {
        throw std::runtime_error("StampedAttentionBackward::runOn called with null compiled attention-backward payload.");
    }

    if (saved_forward_state == nullptr) {
        throw std::runtime_error(
            "Attention backward is not linked to its matching retained real-forward state; "
            "forward replay is not a supported correctness path.");
    }
    const Tensor& forwardOutput = saved_forward_state->output;
    const Tensor& forwardStats = saved_forward_state->stats;
    if (!saved_forward_state->has_valid_stats || !forwardOutput.isInitialized() || !forwardStats.isInitialized()) {
        throw std::runtime_error(
            "Attention backward requires retained cuDNN state produced by its matching real forward, but that forward state is invalid.");
    }
    if (forwardOutput.getDimensions() != dO.getDimensions() || forwardOutput.getDataType() != dO.getDataType() ||
        forwardOutput.getPlacement() != dO.getPlacement()) {
        throw std::runtime_error("Retained attention forward output is incompatible with attention-backward dO.");
    }

    if (compiled_attention_backward->use_ragged_offsets) {
        if (!q_ragged_offsets.has_value() || !kv_ragged_offsets.has_value()) {
            throw std::runtime_error("StampedAttentionBackward requires canonical q/kv row partitions for ragged attention.");
        }
        const auto qOffsetDims = q_ragged_offsets->getDimensions();
        const auto kvOffsetDims = kv_ragged_offsets->getDimensions();
        if (qOffsetDims.size() != 1 || qOffsetDims != kvOffsetDims || qOffsetDims[0] < 2) {
            throw std::runtime_error("StampedAttentionBackward ragged q/kv row partitions must both have shape [B+1].");
        }
    }

    // The descriptor describes each tensor's layout (BSHD as permuted BHSD strides); the tensors go to cuDNN as they are.
    CudnnAttentionBackwardArgs bwdArgs{.q = q,
                                       .k = k,
                                       .v = v,
                                       .o = forwardOutput,
                                       .dO = dO,
                                       .stats = forwardStats,
                                       .dQ = dQ,
                                       .dK = dK,
                                       .dV = dV};
    if (compiled_attention_backward->use_bias) {
        if (!bias.has_value()) {
            throw std::runtime_error("StampedAttentionBackward requires an additive bias tensor but none was provided.");
        }
        bwdArgs.bias = bias.value();
        if (!dBiasScratch.has_value()) {
            throw std::runtime_error("StampedAttentionBackward requires an additive-bias gradient scratch tensor but none was allocated.");
        }
        bwdArgs.dBias = dBiasScratch.value();
    }
    if (compiled_attention_backward->use_padding_mask) {
        if (!seq_len_q.has_value() || !seq_len_kv.has_value()) {
            throw std::runtime_error("StampedAttentionBackward requires q/kv sequence length tensors for padding-mask attention.");
        }
        bwdArgs.seqLenQ = seq_len_q.value();
        bwdArgs.seqLenKv = seq_len_kv.value();
    }
    if (compiled_attention_backward->use_ragged_offsets) {
        if (!q_ragged_offsets.has_value() || !kv_ragged_offsets.has_value() || !ragged_scratch.has_value()) {
            throw std::runtime_error(
                "StampedAttentionBackward requires canonical q/kv row partitions and ragged metadata scratch.");
        }
        bwdArgs.qRowPartitionOffsets = q_ragged_offsets.value();
        bwdArgs.kvRowPartitionOffsets = kv_ragged_offsets.value();
        bwdArgs.raggedScratch = ragged_scratch.value();
    }
    if (compiled_attention_backward->dropout_probability > 0.0f) {
        if (!dropout_seed.has_value() || !dropout_offset.has_value()) {
            throw std::runtime_error("StampedAttentionBackward requires dropout seed/offset tensors for attention dropout.");
        }
        bwdArgs.dropoutSeed = dropout_seed.value();
        bwdArgs.dropoutOffset = dropout_offset.value();
    }
    if (!backward_plan.has_value()) {
        throw std::runtime_error("StampedAttentionBackward has no prepared local cuDNN backward executable plan.");
    }
    std::optional<Tensor> workspace_tensor = backward_workspace.tensorFor(run_stream, "Attention backward");
    CudnnScaledDotProductAttention::instance().backward(backward_plan.value(), bwdArgs, workspace_tensor, run_stream);
}

StampedAttentionBackward::StampedAttentionBackward(std::shared_ptr<CompiledAttentionBackward> compiled,
                                                   const Tensor& q,
                                                   const Tensor& k,
                                                   const Tensor& v,
                                                   const std::optional<Tensor>& bias,
                                                   const std::optional<Tensor>& seq_len_q,
                                                   const std::optional<Tensor>& seq_len_kv,
                                                   const std::optional<Tensor>& q_ragged_offsets,
                                                   const std::optional<Tensor>& kv_ragged_offsets,
                                                   const std::optional<CudnnRaggedAttentionScratch>& ragged_scratch,
                                                   const std::optional<Tensor>& dropout_seed,
                                                   const std::optional<Tensor>& dropout_offset,
                                                   const Tensor& dO,
                                                   const Tensor& dQ,
                                                   const Tensor& dK,
                                                   const Tensor& dV,
                                                   const Tensor& oScratch,
                                                   const Tensor& stats,
                                                   const std::optional<Tensor>& dBiasScratch,
                                                   const Stream& stream,
                                                   std::shared_ptr<AttentionForwardState> saved_forward_state)
    : compiled_attention_backward(std::move(compiled)),
      q(q),
      k(k),
      v(v),
      bias(bias),
      seq_len_q(seq_len_q),
      seq_len_kv(seq_len_kv),
      q_ragged_offsets(q_ragged_offsets),
      kv_ragged_offsets(kv_ragged_offsets),
      ragged_scratch(ragged_scratch),
      dropout_seed(dropout_seed),
      dropout_offset(dropout_offset),
      dO(dO),
      dQ(dQ),
      dK(dK),
      dV(dV),
      oScratch(oScratch),
      stats(stats),
      dBiasScratch(dBiasScratch),
      stream(stream),
      saved_forward_state(std::move(saved_forward_state)),
      outputs{this->dQ, this->dK, this->dV} {
    if (!compiled_attention_backward) {
        throw std::runtime_error("StampedAttentionBackward requires a compiled attention-backward payload.");
    }
    requireAttentionContractTensor(q, "AttentionBackward", "q");
    requireAttentionContractTensor(k, "AttentionBackward", "k");
    requireAttentionContractTensor(v, "AttentionBackward", "v");
    requireAttentionContractTensor(dO, "AttentionBackward", "dO");
    requireAttentionContractTensor(this->dQ, "AttentionBackward", "dQ");
    requireAttentionContractTensor(this->dK, "AttentionBackward", "dK");
    requireAttentionContractTensor(this->dV, "AttentionBackward", "dV");
    if (dropout_seed.has_value()) requireAttentionContractTensor(dropout_seed.value(), "AttentionBackward", "dropout seed");
    if (dropout_offset.has_value()) requireAttentionContractTensor(dropout_offset.value(), "AttentionBackward", "dropout offset");
    if (compiled_attention_backward->use_ragged_offsets && q_ragged_offsets.has_value() && kv_ragged_offsets.has_value()) {
        RowPartitionRuntime::registerLogicalWorkRowPartitionPair(
            q_ragged_offsets.value(), kv_ragged_offsets.value());
    }
    if (this->dBiasScratch.has_value()) {
        outputs.push_back(this->dBiasScratch.value());
    }

    const uint64_t raggedBatchSize = attentionRaggedBatchSize(compiled_attention_backward->use_ragged_offsets,
                                                               q_ragged_offsets,
                                                               kv_ragged_offsets,
                                                               "StampedAttentionBackward");
    CudnnAttentionDescriptor descriptor =
        compiled_attention_backward->descriptorFor(q, k, v, oScratch, raggedBatchSize);
    descriptor.generateStats = true;
    CudnnAttentionBackwardArgs backwardWorkspaceArgs{.q = q,
                                                      .k = k,
                                                      .v = v,
                                                      .o = oScratch,
                                                      .dO = dO,
                                                      .stats = stats,
                                                      .dQ = dQ,
                                                      .dK = dK,
                                                      .dV = dV};
    backwardWorkspaceArgs.bias = bias;
    backwardWorkspaceArgs.dBias = dBiasScratch;
    backward_plan.emplace(
        CudnnScaledDotProductAttention::instance().prepareBackward(descriptor, backwardWorkspaceArgs, stream));
    ensureAttentionExecutionWorkspace(backward_workspace,
                                      dQ.getPlacement(),
                                      backward_plan->workspaceBytes(),
                                      "attention_backward",
                                      attentionWorkspaceDetail(descriptor, compiled_attention_backward->use_ragged_offsets));

    if (this->saved_forward_state != nullptr) {
        if (!this->saved_forward_state->output.isInitialized() || !this->saved_forward_state->stats.isInitialized()) {
            throw std::runtime_error("Attention backward received incomplete retained forward state during stamping.");
        }
        this->oScratch = Tensor();
        this->stats = Tensor();
    }
}

StampedCudaKernel::StampedCudaKernel(std::shared_ptr<CompiledCudaKernel> compiled,
                                     std::vector<Tensor> inputs,
                                     std::vector<TensorScalarBinding> tensor_runtime_scalars,
                                     std::vector<Tensor> outputs,
                                     std::vector<StampedCudaKernelParam> params,
                                     CudaKernelLaunchConfig launch_config,
                                     const Stream& stream)
    : compiled(std::move(compiled)),
      inputs(std::move(inputs)),
      tensor_runtime_scalars(std::move(tensor_runtime_scalars)),
      outputs(std::move(outputs)),
      params(std::move(params)),
      launch_config(launch_config),
      stream(stream) {
    if (!this->compiled) {
        throw std::runtime_error("StampedCudaKernel requires a compiled CUDA kernel.");
    }
    if (this->compiled->kernel == nullptr) {
        throw std::runtime_error("StampedCudaKernel compiled kernel handle is null.");
    }
    if (this->outputs.empty()) {
        throw std::runtime_error("StampedCudaKernel requires at least one output tensor.");
    }
    for (const Tensor& input : this->inputs) {
        if (!input.isInitialized()) {
            throw std::runtime_error("StampedCudaKernel input tensor is not initialized.");
        }
        if (input.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU) {
            throw std::runtime_error("StampedCudaKernel input tensor is not on GPU.");
        }
        if (input.getPlacement().getDeviceNum() != this->compiled->device_num) {
            throw std::runtime_error("StampedCudaKernel input tensor GPU does not match compiled kernel GPU.");
        }
    }
    for (const TensorScalarBinding& binding : this->tensor_runtime_scalars) {
        if (!binding.buffer.isInitialized()) {
            throw std::runtime_error("StampedCudaKernel tensor runtime scalar buffer is not initialized.");
        }
        if (binding.buffer.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU) {
            throw std::runtime_error("StampedCudaKernel tensor runtime scalar buffer is not on GPU.");
        }
        if (binding.buffer.getPlacement().getDeviceNum() != this->compiled->device_num) {
            throw std::runtime_error("StampedCudaKernel tensor runtime scalar GPU does not match compiled kernel GPU.");
        }
    }
    for (const Tensor& output : this->outputs) {
        if (!output.isInitialized()) {
            throw std::runtime_error("StampedCudaKernel output tensor is not initialized.");
        }
        if (output.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU) {
            throw std::runtime_error("StampedCudaKernel output tensor is not on GPU.");
        }
        if (output.getPlacement().getDeviceNum() != this->compiled->device_num) {
            throw std::runtime_error("StampedCudaKernel output tensor GPU does not match compiled kernel GPU.");
        }
    }
    if (this->stream.getGpuNum() != this->compiled->device_num) {
        throw std::runtime_error("StampedCudaKernel stream GPU does not match compiled kernel GPU.");
    }
}

uint32_t StampedCudaKernel::gpuNum() const {
    if (!compiled) {
        throw std::runtime_error("StampedCudaKernel::gpuNum called with no compiled kernel.");
    }
    return static_cast<uint32_t>(compiled->device_num);
}

Tensor StampedCudaKernel::getOutputTensor() const {
    if (outputs.size() != 1) {
        throw std::runtime_error("StampedCudaKernel::getOutputTensor called for a multi-output kernel.");
    }
    return outputs.front();
}

void StampedCudaKernel::run() { runOn(stream); }

void StampedCudaKernel::run(const std::unordered_map<std::string, float>& runtime_scalars) { runOn(stream, runtime_scalars); }

void StampedCudaKernel::runOn(Stream& run_stream) const { runOn(run_stream, {}); }

void StampedCudaKernel::runOn(Stream& run_stream, const std::unordered_map<std::string, float>& runtime_scalars) const {
    if (!compiled || compiled->kernel == nullptr) {
        throw std::runtime_error("StampedCudaKernel::runOn called with no compiled kernel.");
    }
    if (run_stream.getGpuNum() != compiled->device_num) {
        throw std::runtime_error("StampedCudaKernel::runOn stream GPU does not match compiled kernel GPU.");
    }
    if (launch_config.grid.x == 0 || launch_config.grid.y == 0 || launch_config.grid.z == 0 || launch_config.block.x == 0 ||
        launch_config.block.y == 0 || launch_config.block.z == 0) {
        throw std::runtime_error("StampedCudaKernel launch grid/block dimensions must be non-zero.");
    }

    ScopedGpu scoped_gpu(compiled->device_num);

    if (runtime_scalars.empty() && requiresRuntimeScalars()) {
        throw std::runtime_error("StampedCudaKernel::runOn requires runtime scalar values. Call run(runtime_scalars).");
    }

    std::unordered_set<std::string> consumed_runtime_scalar_names;
    consumed_runtime_scalar_names.reserve(runtime_scalars.size());

    std::vector<void*> pointer_values;
    pointer_values.reserve(params.size());
    std::vector<float> runtime_scalar_values;
    runtime_scalar_values.reserve(params.size());
    std::vector<void*> kernel_args;
    kernel_args.reserve(params.size());

    for (const StampedCudaKernelParam& param : params) {
        switch (param.kind) {
            case StampedCudaKernelParam::Kind::TensorInput: {
                if (param.tensor_index >= inputs.size()) {
                    throw std::runtime_error("StampedCudaKernel tensor input parameter index out of range: " + param.name);
                }
                void* ptr = const_cast<void*>(static_cast<const void*>(inputs[param.tensor_index].getMemPtr<void>()));
                pointer_values.push_back(ptr);
                kernel_args.push_back(&pointer_values.back());
                break;
            }
            case StampedCudaKernelParam::Kind::TensorRuntimeScalar: {
                if (param.tensor_index >= tensor_runtime_scalars.size()) {
                    throw std::runtime_error("StampedCudaKernel tensor runtime scalar parameter index out of range: " + param.name);
                }
                const TensorScalarBinding& binding = tensor_runtime_scalars[param.tensor_index];
                auto* base = static_cast<const uint8_t*>(binding.buffer.getMemPtr());
                void* ptr = (void*)(base + binding.byteOffset);
                pointer_values.push_back(ptr);
                kernel_args.push_back(&pointer_values.back());
                break;
            }
            case StampedCudaKernelParam::Kind::HostRuntimeScalar: {
                auto it = runtime_scalars.find(param.name);
                if (it == runtime_scalars.end()) {
                    throw std::runtime_error("Missing value for runtime scalar: " + param.name +
                                             "  - if it was meant to be constant, use a constant scalar instead.");
                }
                runtime_scalar_values.push_back(it->second);
                kernel_args.push_back(&runtime_scalar_values.back());
                consumed_runtime_scalar_names.insert(param.name);
                break;
            }
            case StampedCudaKernelParam::Kind::TensorOutput: {
                if (param.tensor_index >= outputs.size()) {
                    throw std::runtime_error("StampedCudaKernel tensor output parameter index out of range: " + param.name);
                }
                void* ptr = (void*)outputs[param.tensor_index].getMemPtr<void>();
                pointer_values.push_back(ptr);
                kernel_args.push_back(&pointer_values.back());
                break;
            }
            case StampedCudaKernelParam::Kind::Scalar: {
                std::visit([&](const auto& value) { kernel_args.push_back(const_cast<void*>(static_cast<const void*>(&value))); },
                           param.scalar_value);
                break;
            }
            default:
                throw std::runtime_error("StampedCudaKernel encountered unknown parameter kind.");
        }
    }

    for (const auto& [name, _] : runtime_scalars) {
        if (!consumed_runtime_scalar_names.contains(name)) {
            throw std::runtime_error("Unexpected runtime scalar override for stamped CUDA kernel: " + name);
        }
    }

    CU_CHECK(cuLaunchKernel(compiled->kernel,
                            launch_config.grid.x,
                            launch_config.grid.y,
                            launch_config.grid.z,
                            launch_config.block.x,
                            launch_config.block.y,
                            launch_config.block.z,
                            launch_config.dynamic_shared_bytes,
                            reinterpret_cast<CUstream>(run_stream.getStream()),
                            kernel_args.data(),
                            nullptr));
}

bool StampedCudaKernel::requiresRuntimeScalars() const {
    for (const StampedCudaKernelParam& param : params) {
        if (param.kind == StampedCudaKernelParam::Kind::HostRuntimeScalar) {
            return true;
        }
    }
    return false;
}

std::unordered_set<std::string> StampedCudaKernel::runtimeScalarNames() const {
    std::unordered_set<std::string> names;
    for (const StampedCudaKernelParam& param : params) {
        if (param.kind == StampedCudaKernelParam::Kind::HostRuntimeScalar) {
            names.insert(param.name);
        }
    }
    return names;
}

void StampedEquation::run() { runOn(stream); }

void StampedEquation::runOn(Stream& run_stream) const {
    if (!compiledEquation) {
        throw std::runtime_error("StampedEquation::runOn called with null compiled equation.");
    }

    if (outputs.empty()) {
        throw std::runtime_error("StampedEquation::runOn called with no output tensors.");
    }

    for (size_t i = 0; i < compiledEquation->input_kinds.size(); ++i) {
        if (compiledEquation->input_kinds[i] == NamedInput::Kind::RuntimeScalarFp32) {
            throw std::runtime_error("StampedEquation::runOn requires runtime scalar values. Call run(runtime_scalars).");
        }
    }

    EquationRunner::run(compiledEquation, inputs, outputs, run_stream, numElements);
}

void StampedEquation::run(const std::unordered_map<std::string, float>& runtime_scalars) { runOn(stream, runtime_scalars); }

void StampedEquation::runOn(Stream& run_stream, const std::unordered_map<std::string, float>& runtime_scalars) const {
    if (!compiledEquation) {
        throw std::runtime_error("StampedEquation::runOn called with null compiled equation.");
    }

    if (outputs.empty()) {
        throw std::runtime_error("StampedEquation::runOn called with no output tensors.");
    }

    if (runtime_scalars.empty()) {
        runOn(run_stream);
        return;
    }

    // The runtime-scalar slots' values, in slot order, handed to the runner beside the stamp's inputs (which are not
    // copied). Per-thread scratch: no allocation once warm; the runner copies the values before it returns.
    thread_local std::vector<float> runtime_scalar_values;
    runtime_scalar_values.clear();
    size_t distinct_names = 0;
    for (size_t i = 0; i < inputNames.size(); ++i) {
        if (compiledEquation->input_kinds[i] != NamedInput::Kind::RuntimeScalarFp32) {
            continue;
        }

        const std::string& name = inputNames[i];
        auto it = runtime_scalars.find(name);
        if (it == runtime_scalars.end()) {
            throw std::runtime_error("Missing value for runtime scalar: " + name +
                                     "  - if it was meant to be constant, use a constant scalar instead.");
        }
        runtime_scalar_values.push_back(it->second);

        // A name may feed more than one slot: count it once.
        bool earlier = false;
        for (size_t j = 0; j < i && !earlier; ++j) {
            earlier = compiledEquation->input_kinds[j] == NamedInput::Kind::RuntimeScalarFp32 && inputNames[j] == name;
        }
        distinct_names += earlier ? 0 : 1;
    }

    // Every name given was found among the slots, so the counts differ only if some name given feeds no slot.
    if (distinct_names != runtime_scalars.size()) {
        for (const auto& [name, _] : runtime_scalars) {
            bool consumed = false;
            for (size_t i = 0; i < inputNames.size() && !consumed; ++i) {
                consumed = compiledEquation->input_kinds[i] == NamedInput::Kind::RuntimeScalarFp32 && inputNames[i] == name;
            }
            if (!consumed) {
                throw std::runtime_error("Unexpected runtime scalar override for stamped equation: " + name);
            }
        }
    }

    EquationRunner::run(compiledEquation, inputs, outputs, run_stream, numElements, runtime_scalar_values);
}

bool StampedEquation::takesExactlyRuntimeScalars(const std::unordered_map<std::string, float>& runtime_scalars) const {
    size_t distinct_names = 0;
    for (size_t i = 0; i < inputNames.size(); ++i) {
        if (compiledEquation->input_kinds[i] != NamedInput::Kind::RuntimeScalarFp32) {
            continue;
        }
        const std::string& name = inputNames[i];
        if (!runtime_scalars.contains(name)) {
            return false;
        }
        bool earlier = false;
        for (size_t j = 0; j < i && !earlier; ++j) {
            earlier = compiledEquation->input_kinds[j] == NamedInput::Kind::RuntimeScalarFp32 && inputNames[j] == name;
        }
        distinct_names += earlier ? 0 : 1;
    }
    return distinct_names == runtime_scalars.size();
}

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
    : built_reduction(std::move(built)), output(output), stream(stream) {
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

std::optional<uint64_t> RuntimeRaggedFusedFlopAccounting::runtimeLogicalFlopCount(
    uint64_t valid_example_count) const noexcept {
    try {
        const std::optional<uint64_t> active_values =
            runtimeRaggedActiveValueCount(row_partition_offsets, batch_size, max_active_values, valid_example_count);
        if (!active_values.has_value()) {
            return std::nullopt;
        }
        if (active_values.value() == 0) {
            return 0;
        }
        return raggedFlopCheckedAdd(
            raggedFlopCheckedMul(active_values.value(), flops_per_active_value, "RuntimeRaggedFusedFlopAccounting"),
            fixed_flops_when_nonempty,
            "RuntimeRaggedFusedFlopAccounting");
    } catch (...) {
        return std::nullopt;
    }
}

std::optional<uint64_t> RuntimeRaggedFusedByteAccounting::runtimeLogicalByteCount(
    uint64_t valid_example_count) const noexcept {
    try {
        const std::optional<uint64_t> active_values =
            runtimeRaggedActiveValueCount(row_partition_offsets, batch_size, max_active_values, valid_example_count);
        if (!active_values.has_value()) {
            return std::nullopt;
        }
        if (active_values.value() == 0) {
            return 0;
        }
        return raggedFlopCheckedAdd(
            raggedFlopCheckedMul(active_values.value(), bytes_per_active_value, "RuntimeRaggedFusedByteAccounting"),
            fixed_bytes_when_nonempty,
            "RuntimeRaggedFusedByteAccounting");
    } catch (...) {
        return std::nullopt;
    }
}

StampedSegmentedReduction::StampedSegmentedReduction(std::shared_ptr<CompiledSegmentedReduction> compiled,
                                                     const Tensor& input,
                                                     const Tensor& output,
                                                     const Tensor& segment_offsets,
                                                     const Stream& stream)
    : compiled_segmented_reduction(std::move(compiled)), input(input), segment_offsets(segment_offsets), output(output), stream(stream) {
    if (!compiled_segmented_reduction) {
        throw std::runtime_error("StampedSegmentedReduction requires a compiled segmented reduction descriptor.");
    }
    if (input.getDataType() != compiled_segmented_reduction->input_dtype
        || output.getDataType() != compiled_segmented_reduction->output_dtype
        || segment_offsets.getDataType() != compiled_segmented_reduction->offset_dtype) {
        throw std::runtime_error("Segmented-reduction tensor dtypes do not match the compiled descriptor.");
    }

    ReductionOp cub_op;
    switch (compiled_segmented_reduction->op) {
        case ExprOp::SEGMENTED_REDUCE_SUM:
            cub_op = ReductionOp::Sum;
            break;
        case ExprOp::SEGMENTED_REDUCE_MIN:
            cub_op = ReductionOp::Min;
            break;
        case ExprOp::SEGMENTED_REDUCE_MAX:
            cub_op = ReductionOp::Max;
            break;
        case ExprOp::SEGMENTED_REDUCE_MEAN:
            cub_op = ReductionOp::Mean;
            RowPartitionRuntime::registerLogicalWorkNonEmptyRowCount(segment_offsets);
            break;
        default:
            throw std::runtime_error("Unsupported segmented-reduction op.");
    }

    if (input.getDimensions().empty() || input.getDimensions()[0] == 0 ||
        input.getTotalNumElements() % input.getDimensions()[0] != 0 ||
        input.getTotalNumElements() / input.getDimensions()[0] != compiled_segmented_reduction->elements_per_value) {
        throw std::runtime_error("Segmented-reduction elements-per-value metadata does not match the input tensor shape.");
    }

    cub_segmented_reduction = SegmentedReducer(cub_op, output.getDataType())
                                  .stampRuntimeOffsets(input, output, segment_offsets, stream);
    THOR_THROW_IF_FALSE(cub_segmented_reduction->getPath() == ReductionLayout::Segmented);
}

std::optional<uint64_t> StampedSegmentedReduction::runtimeLogicalFlopCount(
    uint64_t valid_example_count) const {
    const std::vector<uint64_t> offset_dims = segment_offsets.getDimensions();
    if (offset_dims.size() != 1 || offset_dims[0] < 2 || input.getDimensions().empty()) {
        return std::nullopt;
    }
    const uint64_t batch_size = offset_dims[0] - 1;
    const uint64_t valid_rows = valid_example_count == 0 ? batch_size : valid_example_count;
    if (valid_rows > batch_size) {
        return std::nullopt;
    }
    const uint64_t max_active_values = input.getDimensions()[0];
    const std::optional<uint64_t> active_values =
        runtimeRaggedActiveValueCount(segment_offsets, batch_size, max_active_values, valid_example_count);
    if (!active_values.has_value()) {
        return std::nullopt;
    }

    uint64_t flops = raggedFlopCheckedMul(active_values.value(),
                                          compiled_segmented_reduction->elements_per_value,
                                          "StampedSegmentedReduction");
    if (compiled_segmented_reduction->op == ExprOp::SEGMENTED_REDUCE_MEAN) {
        // Mean adds one division per output channel for each non-empty valid
        // segment.  The full count and every valid-row prefix are derived while
        // authoritative host offsets are already being published, so telemetry
        // remains O(1) and never scans offsets.
        const std::optional<uint64_t> nonempty_segments =
            valid_rows == batch_size
                ? RowPartitionRuntime::getPublishedHostNonEmptyRowCountIfAvailable(segment_offsets)
                : RowPartitionRuntime::getPublishedHostNonEmptyRowCountForPrefixIfAvailable(
                      segment_offsets, valid_rows);
        if (!nonempty_segments.has_value() || nonempty_segments.value() > valid_rows) {
            return std::nullopt;
        }
        flops = raggedFlopCheckedAdd(
            flops,
            raggedFlopCheckedMul(nonempty_segments.value(),
                                 compiled_segmented_reduction->elements_per_value,
                                 "StampedSegmentedReduction mean"),
            "StampedSegmentedReduction mean");
    }
    return flops;
}

std::optional<uint64_t> StampedSegmentedReduction::runtimeLogicalByteCount(
    uint64_t valid_example_count) const noexcept {
    try {
        const std::vector<uint64_t> offset_dims = segment_offsets.getDimensions();
        if (offset_dims.size() != 1 || offset_dims[0] < 2 || input.getDimensions().empty()) {
            return std::nullopt;
        }
        const uint64_t batch_size = offset_dims[0] - 1;
        const uint64_t valid_rows = valid_example_count == 0 ? batch_size : valid_example_count;
        if (valid_rows > batch_size) {
            return std::nullopt;
        }
        const uint64_t max_active_values = input.getDimensions()[0];
        const std::optional<uint64_t> active_values =
            runtimeRaggedActiveValueCount(segment_offsets, batch_size, max_active_values, valid_example_count);
        if (!active_values.has_value()) {
            return std::nullopt;
        }

        const uint64_t active_input_elements = raggedFlopCheckedMul(
            active_values.value(),
            compiled_segmented_reduction->elements_per_value,
            "StampedSegmentedReduction::runtimeLogicalByteCount input elements");
        const uint64_t valid_output_elements = raggedFlopCheckedMul(
            valid_rows,
            compiled_segmented_reduction->elements_per_value,
            "StampedSegmentedReduction::runtimeLogicalByteCount output elements");
        uint64_t bytes = logicalTensorBytesForActiveElements(
            active_input_elements, input, "StampedSegmentedReduction::runtimeLogicalByteCount input");
        bytes = raggedFlopCheckedAdd(
            bytes,
            logicalTensorBytesForActiveElements(
                valid_output_elements, output, "StampedSegmentedReduction::runtimeLogicalByteCount output"),
            "StampedSegmentedReduction::runtimeLogicalByteCount");
        return bytes;
    } catch (...) {
        return std::nullopt;
    }
}

void StampedSegmentedReduction::run() { runOn(stream); }

void StampedSegmentedReduction::runOn(Stream& run_stream) const {
    if (segmented_arg_reduction != nullptr) {
        segmented_arg_reduction->runOn(run_stream);
        const Tensor& indices = winner_indices.value();
        launchSegmentedMinMaxWinnerValues(input.getMemPtr(),
                                          input.getDataType(),
                                          indices.getMemPtr(),
                                          indices.getDataType(),
                                          output.getMemPtr(),
                                          output.getDataType(),
                                          output.getTotalNumElements(),
                                          compiled_segmented_reduction->op == ExprOp::SEGMENTED_REDUCE_MIN,
                                          run_stream.getStream());
        return;
    }
    THOR_THROW_IF_FALSE(cub_segmented_reduction != nullptr);
    cub_segmented_reduction->runOn(run_stream);
}

bool StampedSegmentedReduction::canProvideWinnerIndicesFor(ArgReductionOp backward_op,
                                                           const Tensor& backward_input,
                                                           const Tensor& backward_offsets,
                                                           DataType index_dtype) const {
    const ExprOp op = compiled_segmented_reduction->op;
    if (op != (backward_op == ArgReductionOp::ArgMin ? ExprOp::SEGMENTED_REDUCE_MIN : ExprOp::SEGMENTED_REDUCE_MAX)) {
        return false;
    }
    if (!tensorMatches(input, backward_input) || !tensorMatches(segment_offsets, backward_offsets)) {
        return false;
    }
    if (!SegmentedArgReducer::isInputDataTypeSupported(input.getDataType()) ||
        !segmentedMinMaxWinnerValuesSupported(input.getDataType(), output.getDataType())) {
        return false;
    }
    if (index_dtype != DataType::UINT32 && index_dtype != DataType::UINT64) {
        return false;
    }
    if (index_dtype == DataType::UINT32 && input.getTotalNumElements() > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }
    // Kept once, in one index type.
    return !winner_indices.has_value() || winner_indices->getDataType() == index_dtype;
}

Tensor StampedSegmentedReduction::retainWinnerIndicesForBackward(DataType index_dtype) {
    if (segmented_arg_reduction != nullptr) {
        THOR_THROW_IF_FALSE(winner_indices->getDataType() == index_dtype);
        return winner_indices.value();
    }
    const ExprOp op = compiled_segmented_reduction->op;
    THOR_THROW_IF_FALSE(op == ExprOp::SEGMENTED_REDUCE_MIN || op == ExprOp::SEGMENTED_REDUCE_MAX);
    Tensor indices;
    {
        ScopedGpuAllocationContext allocation_context("segment_minmax_forward_winner_indices");
        indices = Tensor(input.getPlacement(), TensorDescriptor(index_dtype, output.getDimensions()));
    }
    segmented_arg_reduction =
        SegmentedArgReducer(op == ExprOp::SEGMENTED_REDUCE_MIN ? ArgReductionOp::ArgMin : ArgReductionOp::ArgMax, index_dtype)
            .stampRuntimeOffsets(input, indices, segment_offsets, stream);
    winner_indices = indices;
    cub_segmented_reduction.reset();
    return indices;
}

StampedSegmentedBroadcast::StampedSegmentedBroadcast(std::shared_ptr<CompiledSegmentedBroadcast> compiled,
                                                     const Tensor& per_segment_values,
                                                     const Tensor& segment_offsets,
                                                     const Tensor& output,
                                                     const Stream& stream)
    : compiled_segmented_broadcast(std::move(compiled)),
      per_segment_values(per_segment_values),
      segment_offsets(segment_offsets),
      output(output),
      stream(stream) {
    if (!compiled_segmented_broadcast) {
        throw std::runtime_error("StampedSegmentedBroadcast requires a compiled descriptor.");
    }
    if (per_segment_values.getDataType() != compiled_segmented_broadcast->input_dtype ||
        output.getDataType() != compiled_segmented_broadcast->output_dtype ||
        segment_offsets.getDataType() != compiled_segmented_broadcast->offset_dtype) {
        throw std::runtime_error("StampedSegmentedBroadcast tensor dtypes do not match the compiled descriptor.");
    }
    if (per_segment_values.getDimensions().empty()) {
        throw std::runtime_error("StampedSegmentedBroadcast requires per-segment values with rank >= 1.");
    }
    std::vector<uint64_t> expected_output_dims = per_segment_values.getDimensions();
    expected_output_dims[0] = compiled_segmented_broadcast->max_output_values;
    if (output.getDimensions() != expected_output_dims) {
        throw std::runtime_error("StampedSegmentedBroadcast output shape does not match [max_output_values,D...].");
    }
    if (per_segment_values.getDimensions()[0] == 0 || compiled_segmented_broadcast->max_output_values == 0 ||
        per_segment_values.getTotalNumElements() % per_segment_values.getDimensions()[0] != 0 ||
        per_segment_values.getTotalNumElements() / per_segment_values.getDimensions()[0] !=
            compiled_segmented_broadcast->elements_per_value ||
        output.getTotalNumElements() % compiled_segmented_broadcast->max_output_values != 0 ||
        output.getTotalNumElements() / compiled_segmented_broadcast->max_output_values !=
            compiled_segmented_broadcast->elements_per_value) {
        throw std::runtime_error("StampedSegmentedBroadcast elements-per-value metadata does not match tensor shapes.");
    }
}

std::optional<uint64_t> StampedSegmentedBroadcast::runtimeLogicalFlopCount(
    uint64_t valid_example_count) const {
    const std::vector<uint64_t> offset_dims = segment_offsets.getDimensions();
    if (offset_dims.size() != 1 || offset_dims[0] < 2) {
        return std::nullopt;
    }
    const uint64_t batch_size = offset_dims[0] - 1;
    const uint64_t valid_rows = valid_example_count == 0 ? batch_size : valid_example_count;
    if (valid_rows > batch_size) {
        return std::nullopt;
    }
    const std::optional<uint64_t> active_values =
        runtimeRaggedActiveValueCount(segment_offsets,
                                      batch_size,
                                      compiled_segmented_broadcast->max_output_values,
                                      valid_example_count);
    if (!active_values.has_value()) {
        return std::nullopt;
    }
    uint64_t flops = raggedFlopCheckedMul(active_values.value(),
                                          compiled_segmented_broadcast->elements_per_value,
                                          "StampedSegmentedBroadcast");
    if (compiled_segmented_broadcast->normalize_by_segment_length) {
        flops = raggedFlopCheckedMul(flops, 2, "StampedSegmentedBroadcast normalized");
    }
    return flops;
}

std::optional<uint64_t> StampedSegmentedBroadcast::runtimeLogicalByteCount(
    uint64_t valid_example_count) const noexcept {
    try {
        const std::vector<uint64_t> offset_dims = segment_offsets.getDimensions();
        if (offset_dims.size() != 1 || offset_dims[0] < 2 || per_segment_values.getDimensions().empty()) {
            return std::nullopt;
        }
        const uint64_t batch_size = offset_dims[0] - 1;
        const uint64_t valid_rows = valid_example_count == 0 ? batch_size : valid_example_count;
        if (valid_rows > batch_size || per_segment_values.getDimensions()[0] != batch_size) {
            return std::nullopt;
        }
        const std::optional<uint64_t> active_values =
            runtimeRaggedActiveValueCount(segment_offsets,
                                          batch_size,
                                          compiled_segmented_broadcast->max_output_values,
                                          valid_example_count);
        if (!active_values.has_value()) {
            return std::nullopt;
        }

        // Both sides use the same semantic row prefix.  The segment-side input
        // consists of exactly valid_rows rows (including empty segments), while
        // the packed output consists of hostOffsets[valid_rows] active values.
        // Row offsets themselves are structural metadata and are not logical bytes.
        const uint64_t valid_input_elements = raggedFlopCheckedMul(
            valid_rows,
            compiled_segmented_broadcast->elements_per_value,
            "StampedSegmentedBroadcast::runtimeLogicalByteCount input elements");
        const uint64_t active_output_elements = raggedFlopCheckedMul(
            active_values.value(),
            compiled_segmented_broadcast->elements_per_value,
            "StampedSegmentedBroadcast::runtimeLogicalByteCount output elements");
        uint64_t bytes = logicalTensorBytesForActiveElements(
            valid_input_elements,
            per_segment_values,
            "StampedSegmentedBroadcast::runtimeLogicalByteCount input");
        bytes = raggedFlopCheckedAdd(
            bytes,
            logicalTensorBytesForActiveElements(
                active_output_elements, output, "StampedSegmentedBroadcast::runtimeLogicalByteCount output"),
            "StampedSegmentedBroadcast::runtimeLogicalByteCount");
        return bytes;
    } catch (...) {
        return std::nullopt;
    }
}

void StampedSegmentedBroadcast::run() { runOn(stream); }

void StampedSegmentedBroadcast::runOn(Stream& run_stream) const {
    launchSegmentedBroadcast(per_segment_values,
                             segment_offsets,
                             output,
                             compiled_segmented_broadcast->normalize_by_segment_length,
                             run_stream);
}

struct RaggedConv1dPaddedForwardState {
    std::shared_ptr<PaddedRaggedSequence> input_padded;
    std::shared_ptr<PaddedRaggedSequence> output_padded;
    std::shared_ptr<CompiledConvolution> dense_convolution;
    Tensor filter_2d;
    // T7R5/T8A fixes both the runtime shape domain and every cuDNN execution
    // plan during stamping. Runtime may only select from this immutable family.
    std::vector<uint64_t> width_capacity_family;
    std::vector<std::shared_ptr<BuiltConvolution>> prebuilt_convolutions;
    // A lease on the stamping stream's scratch; the stage always runs on that stream.
    StageScratch cudnn_workspace;
    uint64_t cudnn_workspace_bytes = 0;
};

struct RaggedConv1dPaddedBackwardDataState {
    // PRS3 inserts an explicit graph-visible sanitation stage before cuDNN.
    // dgrad therefore consumes the retained dY generation directly.
    std::shared_ptr<PaddedRaggedSequence> grad_output_padded;
    std::shared_ptr<PaddedRaggedSequence> output_padded;
    std::shared_ptr<CompiledConvolutionBackward> dense_dgrad;
    Tensor filter_2d;
    std::vector<uint64_t> width_capacity_family;
    std::vector<std::shared_ptr<BuiltConvolution>> prebuilt_dgrads;
    // A lease on the stamping stream's scratch; the stage always runs on that stream.
    StageScratch cudnn_workspace;
    uint64_t cudnn_workspace_bytes = 0;
};

struct RaggedConv1dPaddedBackwardFilterState {
    // PRS3 prepares both retained inputs in place before this vendor stage.
    std::shared_ptr<PaddedRaggedSequence> input_padded;
    std::shared_ptr<PaddedRaggedSequence> grad_output_padded;
    std::shared_ptr<CompiledConvolutionBackward> dense_wgrad;
    std::vector<uint64_t> width_capacity_family;
    std::vector<std::shared_ptr<BuiltConvolution>> prebuilt_wgrads;
    // A lease on the stamping stream's scratch; the stage always runs on that stream.
    StageScratch cudnn_workspace;
    uint64_t cudnn_workspace_bytes = 0;
};


namespace {

bool t7r5CudnnValueDTypeSupported(DataType dtype) {
    return dtype == DataType::FP16 || dtype == DataType::BF16 || dtype == DataType::FP32;
}

uint64_t t7r5CheckedMul(uint64_t lhs, uint64_t rhs, const char* label) {
    if (lhs != 0 && rhs > std::numeric_limits<uint64_t>::max() / lhs) {
        throw std::invalid_argument(std::string(label) + " overflows uint64_t.");
    }
    return lhs * rhs;
}

std::optional<uint64_t> runtimeLogicalRaggedConv1dFlops(const Tensor& row_offsets,
                                                        uint64_t batch_size,
                                                        uint64_t max_active_values,
                                                        uint64_t input_channels,
                                                        uint64_t output_channels,
                                                        uint64_t kernel_width,
                                                        uint64_t groups,
                                                        const char* operation_name,
                                                        uint64_t valid_example_count = 0) {
    if (groups == 0 || input_channels % groups != 0 || output_channels % groups != 0) {
        throw std::runtime_error(std::string(operation_name) +
                                 " has invalid grouped channel metadata while computing runtime logical FLOPs.");
    }

    // LWA-4D: use only the authoritative host-published semantic prefix.
    // This is O(1): complete batches read the cached active-value scalar and
    // partial batches read exactly hostOffsets[valid_example_count]. No row
    // scan, device observation, synchronization, or padded-width inspection is
    // permitted in logical-work telemetry.
    const std::optional<uint64_t> active_values =
        runtimeRaggedActiveValueCount(row_offsets, batch_size, max_active_values, valid_example_count);
    if (!active_values.has_value()) {
        return std::nullopt;
    }

    uint64_t macs = t7r5CheckedMul(active_values.value(), output_channels, operation_name);
    macs = t7r5CheckedMul(macs, input_channels / groups, operation_name);
    macs = t7r5CheckedMul(macs, kernel_width, operation_name);
    return t7r5CheckedMul(macs, 2, operation_name);
}

uint64_t logicalRaggedConv1dFilterElements(uint64_t input_channels,
                                          uint64_t output_channels,
                                          uint64_t kernel_width,
                                          uint64_t groups,
                                          const char* operation_name) {
    if (groups == 0 || input_channels % groups != 0 || output_channels % groups != 0) {
        throw std::runtime_error(std::string(operation_name) +
                                 " has invalid grouped channel metadata while computing logical bytes.");
    }
    uint64_t elements = t7r5CheckedMul(output_channels, input_channels / groups, operation_name);
    return t7r5CheckedMul(elements, kernel_width, operation_name);
}

uint64_t t7r5ElementSizeBytes(DataType dtype) {
    const float bytes = TensorDescriptor::getElementSizeInBytes(dtype);
    const uint64_t rounded = static_cast<uint64_t>(bytes);
    if (rounded == 0 || static_cast<float>(rounded) != bytes) {
        throw std::invalid_argument("Ragged Conv1D padded plan requires a whole-byte value dtype.");
    }
    return rounded;
}

PaddedRaggedSequencePlan makeStructuralPaddedPlan(const CompiledPaddedRaggedSequenceLayout& layout,
                                                  uint64_t width_capacity) {
    PaddedRaggedSequencePlan plan;
    plan.valuesDataType = layout.values_dtype;
    plan.offsetsDataType = layout.offset_dtype;
    plan.batchSize = layout.batch_size;
    plan.maxTotalValues = layout.max_total_values;
    plan.maxValuesPerRow = layout.max_values_per_row;
    plan.channels = layout.channels;
    plan.activeValues = 0;
    plan.widthCapacity = width_capacity;
    plan.valueElements = t7r5CheckedMul(
        t7r5CheckedMul(plan.batchSize, plan.channels, "padded ragged B*C"),
        width_capacity,
        "padded ragged B*C*W");
    plan.valueBytes =
        t7r5CheckedMul(plan.valueElements, t7r5ElementSizeBytes(layout.values_dtype), "padded ragged value bytes");
    return plan;
}

PaddedRaggedSequencePlan makeT7r5StructuralPaddedPlan(const CompiledRaggedConv1dCausal& compiled,
                                                      uint64_t channels,
                                                      DataType dtype,
                                                      uint64_t width_capacity) {
    return makeStructuralPaddedPlan(
        CompiledPaddedRaggedSequenceLayout{
            dtype, compiled.offset_dtype, compiled.batch_size, compiled.max_active_values, compiled.max_values_per_row, channels},
        width_capacity);
}

void preparePaddedForCurrentPartition(PaddedRaggedSequence& padded,
                                      const CompiledPaddedRaggedSequenceLayout& layout,
                                      const std::vector<uint64_t>& width_capacity_family) {
    if (width_capacity_family.empty()) {
        throw std::runtime_error("Padded ragged value has an empty placement-time width-capacity family.");
    }
    RowPartitionRuntime row_partition(
        padded.getRowOffsets(),
        RowPartitionDescriptor(layout.batch_size, layout.max_total_values, layout.offset_dtype, layout.max_values_per_row));
    const uint64_t max_active_row_length = row_partition.requireHostMaxActiveRowLength();
    const uint64_t width_capacity =
        chooseRaggedConv1dWidthCapacity(max_active_row_length, width_capacity_family);
    padded.reconfigure(preparePaddedRaggedSequencePlan(row_partition, layout.channels, layout.values_dtype, width_capacity));
}

std::shared_ptr<CompiledConvolutionBackward> makeT9aDenseDgradDescriptor(
    const CompiledRaggedConv1dCausalBackwardData& ragged) {
    ConvolutionSpatial2d spatial;
    spatial.stride_h = 1;
    spatial.stride_w = 1;
    spatial.dilation_h = 1;
    spatial.dilation_w = ragged.dilation;
    spatial.pre_padding_h = 0;
    spatial.post_padding_h = 0;
    const ConvolutionSpatial1d causal = ConvolutionSpatial1d::causal(ragged.kernel_width, 1, ragged.dilation);
    spatial.pre_padding_w = causal.pre_padding;
    spatial.post_padding_w = causal.post_padding;
    return std::make_shared<CompiledConvolutionBackward>(ExprOp::CONV2D_BACKWARD_DATA,
                                                          spatial,
                                                          ragged.filter_dtype,
                                                          ragged.grad_output_dtype,
                                                          ragged.output_dtype,
                                                          ragged.compute_dtype,
                                                          std::vector<uint64_t>{},
                                                          ragged.groups);
}

std::shared_ptr<CompiledConvolutionBackward> makeT9bDenseWgradDescriptor(
    const CompiledRaggedConv1dCausalBackwardFilter& ragged) {
    ConvolutionSpatial2d spatial;
    spatial.stride_h = 1;
    spatial.stride_w = 1;
    spatial.dilation_h = 1;
    spatial.dilation_w = ragged.dilation;
    spatial.pre_padding_h = 0;
    spatial.post_padding_h = 0;
    const ConvolutionSpatial1d causal = ConvolutionSpatial1d::causal(ragged.kernel_width, 1, ragged.dilation);
    spatial.pre_padding_w = causal.pre_padding;
    spatial.post_padding_w = causal.post_padding;
    return std::make_shared<CompiledConvolutionBackward>(ExprOp::CONV2D_BACKWARD_FILTER,
                                                          spatial,
                                                          ragged.input_dtype,
                                                          ragged.grad_output_dtype,
                                                          ragged.output_dtype,
                                                          ragged.compute_dtype,
                                                          std::vector<uint64_t>{ragged.output_channels,
                                                                                ragged.input_channels / ragged.groups,
                                                                                1,
                                                                                ragged.kernel_width},
                                                          ragged.groups);
}

// A padded ragged value at width W as a cuDNN convolution operand: the first B*C*W elements of its retained storage,
// seen as [B, C, 1, W]. No view is made, and the value's runtime-selected W is not changed.
ConvolutionOperand paddedConvolutionOperand(const PaddedRaggedSequence& value, uint64_t width_capacity) {
    return ConvolutionOperand(value.paddedValuesForWidth(width_capacity), value.paddedDimensionsForWidth(width_capacity));
}

std::shared_ptr<CompiledConvolution> makeT7r5DenseConvolutionDescriptor(const CompiledRaggedConv1dCausal& ragged) {
    ConvolutionSpatial2d spatial;
    spatial.stride_h = 1;
    spatial.stride_w = 1;
    spatial.dilation_h = 1;
    spatial.dilation_w = ragged.dilation;
    spatial.pre_padding_h = 0;
    spatial.post_padding_h = 0;
    const ConvolutionSpatial1d causal = ConvolutionSpatial1d::causal(ragged.kernel_width, 1, ragged.dilation);
    spatial.pre_padding_w = causal.pre_padding;
    spatial.post_padding_w = causal.post_padding;
    return std::make_shared<CompiledConvolution>(spatial,
                                                 ragged.input_dtype,
                                                 ragged.filter_dtype,
                                                 ragged.output_dtype,
                                                 ragged.compute_dtype,
                                                 ragged.groups);
}

void allocateT7r5Workspace(RaggedConv1dPaddedForwardState& state,
                           const Stream& stream,
                           uint64_t required_bytes) {
    state.cudnn_workspace_bytes = required_bytes;
    state.cudnn_workspace = StageScratch::leased(stream,
                                                 required_bytes,
                                                 "ragged_conv1d_padded_cudnn_forward",
                                                 "single max cuDNN workspace across placement-built padded-width plans");
}

void buildT7r5PlanFamily(RaggedConv1dPaddedForwardState& state,
                         const CompiledRaggedConv1dCausal& compiled,
                         const Tensor& filter,
                         const Stream& stream) {
    if (!t7r5CudnnValueDTypeSupported(compiled.input_dtype) ||
        !t7r5CudnnValueDTypeSupported(compiled.filter_dtype) ||
        !t7r5CudnnValueDTypeSupported(compiled.output_dtype)) {
        throw std::runtime_error(
            "Ragged Conv1D padded cuDNN forward currently supports FP16, BF16, and FP32 value/filter/output dtypes; "
            "no alternate convolution backend is used.");
    }
    if (!state.input_padded || !state.output_padded) {
        throw std::runtime_error("T8A ragged Conv1D requires preallocated padded input and output values.");
    }
    if (state.width_capacity_family.empty()) {
        throw std::runtime_error("Ragged Conv1D placement produced an empty width-capacity family.");
    }

    state.filter_2d = filter;
    state.filter_2d.reshape(
        {compiled.output_channels, compiled.input_channels / compiled.groups, 1, compiled.kernel_width});
    state.dense_convolution = makeT7r5DenseConvolutionDescriptor(compiled);

    uint64_t max_workspace_bytes = 0;
    for (uint64_t width_capacity : state.width_capacity_family) {
        // Build every cuDNN plan against the width-W batch of the retained
        // backing storage. Stamping must not change the runtime-selected W or
        // active population carried by either retained physical value. This is
        // the same non-mutating placement-time contract used by dgrad/wgrad.
        const ConvolutionOperand padded_input = paddedConvolutionOperand(*state.input_padded, width_capacity);
        const ConvolutionOperand padded_output = paddedConvolutionOperand(*state.output_padded, width_capacity);
        std::shared_ptr<BuiltConvolution> built =
            StampedEquation::buildConvolution(state.dense_convolution,
                                              padded_input,
                                              state.filter_2d,
                                              padded_output,
                                              stream,
                                              padded_input.getPlacement().getDeviceNum());
        if (!built) {
            throw std::runtime_error("Ragged Conv1D placement failed to build a cuDNN convolution plan.");
        }
        max_workspace_bytes = std::max(max_workspace_bytes, static_cast<uint64_t>(built->workspace_bytes));
        state.prebuilt_convolutions.push_back(std::move(built));
    }

    if (state.prebuilt_convolutions.size() != state.width_capacity_family.size()) {
        throw std::runtime_error("Ragged Conv1D placement did not prebuild the complete width-capacity plan family.");
    }

    allocateT7r5Workspace(state, stream, max_workspace_bytes);
}

void prepareT7r5OutputForRetainedInput(RaggedConv1dPaddedForwardState& state,
                                        const CompiledRaggedConv1dCausal& compiled) {
    if (!state.input_padded || !state.output_padded || !state.dense_convolution ||
        state.prebuilt_convolutions.size() != state.width_capacity_family.size()) {
        throw std::runtime_error(
            "Ragged Conv1D padded cuDNN plan family was not completely prepared during stamping.");
    }

    // T8A selects W exactly once when a packed value enters a retained padded
    // region. Compatible producers preserve that selected physical width in
    // their output value, so downstream Conv1D stages must not independently
    // re-read extent metadata or re-select a shape.
    const PaddedRaggedSequencePlan& input_plan = state.input_padded->getPlan();
    if (input_plan.valuesDataType != compiled.input_dtype || input_plan.offsetsDataType != compiled.offset_dtype ||
        input_plan.batchSize != compiled.batch_size || input_plan.maxTotalValues != compiled.max_active_values ||
        input_plan.maxValuesPerRow != compiled.max_values_per_row || input_plan.channels != compiled.input_channels) {
        throw std::runtime_error("Ragged Conv1D retained input plan does not match its compiled representation.");
    }
    if (input_plan.widthCapacity != 0) {
        const auto capacity = std::lower_bound(
            state.width_capacity_family.begin(), state.width_capacity_family.end(), input_plan.widthCapacity);
        if (capacity == state.width_capacity_family.end() || *capacity != input_plan.widthCapacity) {
            throw std::runtime_error(
                "Ragged Conv1D retained input selected a width outside its placement-time capacity family.");
        }
        const uint64_t dense_value_capacity =
            t7r5CheckedMul(input_plan.batchSize, input_plan.widthCapacity, "retained padded B*W capacity");
        if (input_plan.activeValues > dense_value_capacity) {
            throw std::runtime_error(
                "Ragged Conv1D retained input active population exceeds its selected padded width capacity.");
        }
    } else if (input_plan.activeValues != 0) {
        throw std::runtime_error("Ragged Conv1D retained width-0 input cannot contain active values.");
    }

    PaddedRaggedSequencePlan output_plan =
        makeT7r5StructuralPaddedPlan(compiled, compiled.output_channels, compiled.output_dtype, input_plan.widthCapacity);
    output_plan.activeValues = input_plan.activeValues;
    state.output_padded->reconfigure(std::move(output_plan));
}

std::shared_ptr<BuiltConvolution> t7r5PrebuiltConvolutionForWidth(const RaggedConv1dPaddedForwardState& state,
                                                                 uint64_t width_capacity) {
    const auto capacity =
        std::lower_bound(state.width_capacity_family.begin(), state.width_capacity_family.end(), width_capacity);
    if (capacity == state.width_capacity_family.end() || *capacity != width_capacity) {
        throw std::runtime_error(
            "Ragged Conv1D runtime selected a width outside its placement-time capacity family.");
    }
    const size_t plan_index = static_cast<size_t>(capacity - state.width_capacity_family.begin());
    if (plan_index >= state.prebuilt_convolutions.size() || !state.prebuilt_convolutions[plan_index]) {
        throw std::runtime_error(
            "Ragged Conv1D runtime selected a width whose cuDNN plan was not prebuilt during stamping.");
    }
    return state.prebuilt_convolutions[plan_index];
}

void allocateT9aWorkspace(RaggedConv1dPaddedBackwardDataState& state,
                          const Stream& stream,
                          uint64_t required_bytes) {
    state.cudnn_workspace_bytes = required_bytes;
    state.cudnn_workspace = StageScratch::leased(stream,
                                                 required_bytes,
                                                 "ragged_conv1d_padded_cudnn_backward_data",
                                                 "single max cuDNN workspace across placement-built padded-width dgrad plans");
}

void buildT9aDgradPlanFamily(RaggedConv1dPaddedBackwardDataState& state,
                             const CompiledRaggedConv1dCausalBackwardData& compiled,
                             const Tensor& filter,
                             const Stream& stream) {
    if (!t7r5CudnnValueDTypeSupported(compiled.filter_dtype) ||
        !t7r5CudnnValueDTypeSupported(compiled.grad_output_dtype) ||
        !t7r5CudnnValueDTypeSupported(compiled.output_dtype)) {
        throw std::runtime_error(
            "Ragged Conv1D padded cuDNN dgrad currently supports FP16, BF16, and FP32 dtypes; no alternate backend is used.");
    }
    if (!state.grad_output_padded || !state.output_padded) {
        throw std::runtime_error("T9A ragged Conv1D dgrad requires retained dY and padded dX.");
    }
    if (state.width_capacity_family.empty()) {
        throw std::runtime_error("Ragged Conv1D dgrad placement produced an empty width-capacity family.");
    }

    state.filter_2d = filter;
    state.filter_2d.reshape(
        {compiled.output_channels, compiled.input_channels / compiled.groups, 1, compiled.kernel_width});
    state.dense_dgrad = makeT9aDenseDgradDescriptor(compiled);

    uint64_t max_workspace_bytes = 0;
    for (uint64_t width_capacity : state.width_capacity_family) {
        // Build every cuDNN plan directly against the retained backing storage,
        // without changing the runtime-selected representation plan.
        const ConvolutionOperand padded_dy = paddedConvolutionOperand(*state.grad_output_padded, width_capacity);
        const ConvolutionOperand padded_dx = paddedConvolutionOperand(*state.output_padded, width_capacity);
        std::shared_ptr<BuiltConvolution> built = StampedEquation::buildConvolutionBackward(
            state.dense_dgrad,
            state.filter_2d,
            padded_dy,
            padded_dx,
            stream,
            padded_dx.getPlacement().getDeviceNum());
        if (!built) {
            throw std::runtime_error("Ragged Conv1D dgrad placement failed to build a cuDNN backward-data plan.");
        }
        max_workspace_bytes = std::max(max_workspace_bytes, static_cast<uint64_t>(built->workspace_bytes));
        state.prebuilt_dgrads.push_back(std::move(built));
    }

    if (state.prebuilt_dgrads.size() != state.width_capacity_family.size()) {
        throw std::runtime_error("Ragged Conv1D dgrad placement did not prebuild the complete width-capacity plan family.");
    }
    allocateT9aWorkspace(state, stream, max_workspace_bytes);
}

void prepareT9aDgradForRetainedGradOutput(RaggedConv1dPaddedBackwardDataState& state,
                                           const CompiledRaggedConv1dCausalBackwardData& compiled) {
    if (!state.grad_output_padded || !state.output_padded || !state.dense_dgrad ||
        state.prebuilt_dgrads.size() != state.width_capacity_family.size()) {
        throw std::runtime_error("Ragged Conv1D dgrad plan family was not completely prepared during stamping.");
    }

    // The retained dY already carries the region's selected W. dgrad must inherit
    // it verbatim; independently re-reading the partition would violate the T8A
    // one-width-per-retained-region contract.
    const PaddedRaggedSequencePlan& dy_plan = state.grad_output_padded->getPlan();
    if (dy_plan.valuesDataType != compiled.grad_output_dtype || dy_plan.offsetsDataType != compiled.offset_dtype ||
        dy_plan.batchSize != compiled.batch_size || dy_plan.maxTotalValues != compiled.max_active_values ||
        dy_plan.maxValuesPerRow != compiled.max_values_per_row || dy_plan.channels != compiled.output_channels) {
        throw std::runtime_error("Ragged Conv1D dgrad retained dY plan does not match its compiled representation.");
    }
    if (dy_plan.widthCapacity != 0) {
        const auto capacity =
            std::lower_bound(state.width_capacity_family.begin(), state.width_capacity_family.end(), dy_plan.widthCapacity);
        if (capacity == state.width_capacity_family.end() || *capacity != dy_plan.widthCapacity) {
            throw std::runtime_error("Ragged Conv1D dgrad retained dY selected W outside its placement-time family.");
        }
        const uint64_t dense_value_capacity =
            t7r5CheckedMul(dy_plan.batchSize, dy_plan.widthCapacity, "T9A retained padded dY B*W capacity");
        if (dy_plan.activeValues > dense_value_capacity) {
            throw std::runtime_error("Ragged Conv1D dgrad active dY population exceeds its selected padded width.");
        }
    } else if (dy_plan.activeValues != 0) {
        throw std::runtime_error("Ragged Conv1D dgrad width-0 dY cannot contain active values.");
    }

    PaddedRaggedSequencePlan dx_plan = makeStructuralPaddedPlan(compiled.padded_output_layout, dy_plan.widthCapacity);
    dx_plan.activeValues = dy_plan.activeValues;
    state.output_padded->reconfigure(std::move(dx_plan));
}

std::shared_ptr<BuiltConvolution> t9aPrebuiltDgradForWidth(const RaggedConv1dPaddedBackwardDataState& state,
                                                           uint64_t width_capacity) {
    const auto capacity =
        std::lower_bound(state.width_capacity_family.begin(), state.width_capacity_family.end(), width_capacity);
    if (capacity == state.width_capacity_family.end() || *capacity != width_capacity) {
        throw std::runtime_error("Ragged Conv1D dgrad runtime selected W outside its placement-time family.");
    }
    const size_t plan_index = static_cast<size_t>(capacity - state.width_capacity_family.begin());
    if (plan_index >= state.prebuilt_dgrads.size() || !state.prebuilt_dgrads[plan_index]) {
        throw std::runtime_error("Ragged Conv1D dgrad selected W whose cuDNN plan was not prebuilt during stamping.");
    }
    return state.prebuilt_dgrads[plan_index];
}

void allocateT9bWorkspace(RaggedConv1dPaddedBackwardFilterState& state,
                          const Stream& stream,
                          uint64_t required_bytes) {
    state.cudnn_workspace_bytes = required_bytes;
    state.cudnn_workspace = StageScratch::leased(stream,
                                                 required_bytes,
                                                 "ragged_conv1d_padded_cudnn_backward_filter",
                                                 "single max cuDNN workspace across placement-built padded-width wgrad plans");
}

void buildT9bWgradPlanFamily(RaggedConv1dPaddedBackwardFilterState& state,
                             const CompiledRaggedConv1dCausalBackwardFilter& compiled,
                             const Tensor& output,
                             const Stream& stream) {
    if (!t7r5CudnnValueDTypeSupported(compiled.input_dtype) ||
        !t7r5CudnnValueDTypeSupported(compiled.grad_output_dtype) ||
        !t7r5CudnnValueDTypeSupported(compiled.output_dtype)) {
        throw std::runtime_error(
            "Ragged Conv1D padded cuDNN wgrad currently supports FP16, BF16, and FP32 dtypes; no alternate backend is used.");
    }
    if (!state.input_padded || !state.grad_output_padded) {
        throw std::runtime_error("T9B ragged Conv1D wgrad requires retained X and dY.");
    }
    state.dense_wgrad = makeT9bDenseWgradDescriptor(compiled);
    Tensor output_2d = output;
    output_2d.reshape({compiled.output_channels, compiled.input_channels / compiled.groups, 1, compiled.kernel_width});
    uint64_t max_workspace_bytes = 0;
    for (uint64_t width_capacity : state.width_capacity_family) {
        // Build directly against retained X/dY storage without changing either
        // value's runtime-selected W.
        const ConvolutionOperand x = paddedConvolutionOperand(*state.input_padded, width_capacity);
        const ConvolutionOperand dy = paddedConvolutionOperand(*state.grad_output_padded, width_capacity);
        std::shared_ptr<BuiltConvolution> built = StampedEquation::buildConvolutionBackward(
            state.dense_wgrad, x, dy, output_2d, stream, output.getPlacement().getDeviceNum());
        if (!built) throw std::runtime_error("Ragged Conv1D wgrad placement failed to build a cuDNN backward-filter plan.");
        max_workspace_bytes = std::max(max_workspace_bytes, static_cast<uint64_t>(built->workspace_bytes));
        state.prebuilt_wgrads.push_back(std::move(built));
    }
    if (state.prebuilt_wgrads.size() != state.width_capacity_family.size()) {
        throw std::runtime_error("Ragged Conv1D wgrad placement did not prebuild the complete width-capacity plan family.");
    }
    allocateT9bWorkspace(state, stream, max_workspace_bytes);
}

void prepareT9bWgradForRetainedInputs(RaggedConv1dPaddedBackwardFilterState& state,
                                       const CompiledRaggedConv1dCausalBackwardFilter& compiled) {
    const PaddedRaggedSequencePlan& x_plan = state.input_padded->getPlan();
    const PaddedRaggedSequencePlan& dy_plan = state.grad_output_padded->getPlan();
    if (x_plan.valuesDataType != compiled.input_dtype || x_plan.channels != compiled.input_channels ||
        dy_plan.valuesDataType != compiled.grad_output_dtype || dy_plan.channels != compiled.output_channels ||
        x_plan.offsetsDataType != compiled.offset_dtype || dy_plan.offsetsDataType != compiled.offset_dtype ||
        x_plan.batchSize != compiled.batch_size || dy_plan.batchSize != compiled.batch_size ||
        x_plan.maxTotalValues != compiled.max_active_values || dy_plan.maxTotalValues != compiled.max_active_values ||
        x_plan.maxValuesPerRow != compiled.max_values_per_row || dy_plan.maxValuesPerRow != compiled.max_values_per_row) {
        throw std::runtime_error("Ragged Conv1D wgrad retained X/dY plans do not match the compiled representation.");
    }
    // dY carries the backward region's selected W. Saved X must agree exactly;
    // wgrad never independently selects a runtime width.
    if (x_plan.widthCapacity != dy_plan.widthCapacity || x_plan.activeValues != dy_plan.activeValues) {
        throw std::runtime_error("Ragged Conv1D wgrad retained X and dY must share selected W and active population.");
    }
    if (dy_plan.widthCapacity != 0) {
        const auto it = std::lower_bound(state.width_capacity_family.begin(), state.width_capacity_family.end(), dy_plan.widthCapacity);
        if (it == state.width_capacity_family.end() || *it != dy_plan.widthCapacity) {
            throw std::runtime_error("Ragged Conv1D wgrad selected W outside its placement-time family.");
        }
        const uint64_t dense_value_capacity =
            t7r5CheckedMul(dy_plan.batchSize, dy_plan.widthCapacity, "T9B retained padded B*W capacity");
        if (dy_plan.activeValues > dense_value_capacity) {
            throw std::runtime_error("Ragged Conv1D wgrad active population exceeds its selected padded width.");
        }
    } else if (dy_plan.activeValues != 0) {
        throw std::runtime_error("Ragged Conv1D wgrad width-0 inputs cannot contain active values.");
    }
}

std::shared_ptr<BuiltConvolution> t9bPrebuiltWgradForWidth(const RaggedConv1dPaddedBackwardFilterState& state,
                                                           uint64_t width_capacity) {
    const auto it = std::lower_bound(state.width_capacity_family.begin(), state.width_capacity_family.end(), width_capacity);
    if (it == state.width_capacity_family.end() || *it != width_capacity) {
        throw std::runtime_error("Ragged Conv1D wgrad runtime selected W outside its placement-time family.");
    }
    const size_t index = static_cast<size_t>(it - state.width_capacity_family.begin());
    if (index >= state.prebuilt_wgrads.size() || !state.prebuilt_wgrads[index]) {
        throw std::runtime_error("Ragged Conv1D wgrad selected W whose cuDNN plan was not prebuilt during stamping.");
    }
    return state.prebuilt_wgrads[index];
}

void validatePaddedLayoutMatches(const PaddedRaggedSequence& value,
                                 const CompiledPaddedRaggedSequenceLayout& layout,
                                 const char* role) {
    const PaddedRaggedSequencePlan& plan = value.getPlan();
    if (plan.valuesDataType != layout.values_dtype || plan.offsetsDataType != layout.offset_dtype ||
        plan.batchSize != layout.batch_size || plan.maxTotalValues != layout.max_total_values ||
        plan.maxValuesPerRow != layout.max_values_per_row || plan.channels != layout.channels) {
        throw std::runtime_error(std::string("T8A padded ragged ") + role + " does not match its compiled representation.");
    }
}

}  // namespace

StampedPaddedRaggedPack::StampedPaddedRaggedPack(CompiledPaddedRaggedSequenceLayout layout,
                                                 std::vector<uint64_t> width_capacities,
                                                 const Tensor& packed_values,
                                                 std::shared_ptr<PaddedRaggedSequence> padded_values,
                                                 const Stream& stream)
    : layout(std::move(layout)),
      width_capacities(std::move(width_capacities)),
      packed_values(packed_values),
      padded_values(std::move(padded_values)),
      stream(stream) {
    if (!this->padded_values) {
        throw std::runtime_error("StampedPaddedRaggedPack requires a padded destination.");
    }
    validatePaddedLayoutMatches(*this->padded_values, this->layout, "pack destination");
    if (this->packed_values.getDataType() != this->layout.values_dtype ||
        this->packed_values.getDimensions() !=
            std::vector<uint64_t>({this->layout.max_total_values, this->layout.channels}) ||
        this->packed_values.getPlacement() != this->padded_values->getPaddedValuesStorage().getPlacement() ||
        !this->packed_values.isDenseContiguous()) {
        throw std::runtime_error(
            "StampedPaddedRaggedPack packed source must be a dense tensor matching its compiled representation.");
    }
    if (this->width_capacities.empty() || this->width_capacities.back() < this->layout.max_values_per_row) {
        throw std::runtime_error("StampedPaddedRaggedPack requires a complete placement-time width family.");
    }

    for (const uint64_t width_capacity : this->width_capacities) {
        if (width_capacity == 0 || width_capacity > this->layout.max_values_per_row) {
            throw std::runtime_error("StampedPaddedRaggedPack width family contains an invalid capacity.");
        }
        const auto [it, inserted] = launch_plan_by_width.emplace(
            width_capacity,
            preparePaddedRaggedPackLaunchPlan(this->layout.batch_size,
                                              this->layout.max_total_values,
                                              this->layout.channels,
                                              width_capacity,
                                              this->layout.values_dtype,
                                              this->layout.offset_dtype));
        if (!inserted) {
            throw std::runtime_error("StampedPaddedRaggedPack width family contains duplicate capacities.");
        }
        (void)it;
    }
}

void StampedPaddedRaggedPack::run() { runOn(stream); }

void StampedPaddedRaggedPack::runOn(Stream& run_stream) const {
    if (run_stream.getGpuNum() != packed_values.getPlacement().getDeviceNum()) {
        throw std::runtime_error("Padded ragged pack stream GPU does not match tensor placement.");
    }
    preparePaddedForCurrentPartition(*padded_values, layout, width_capacities);
    const uint64_t width_capacity = padded_values->getPlan().widthCapacity;
    if (width_capacity == 0) {
        return;
    }
    const auto launch_plan = launch_plan_by_width.find(width_capacity);
    if (launch_plan == launch_plan_by_width.end()) {
        throw std::runtime_error("StampedPaddedRaggedPack selected a width whose CUDA launch plan was not prebuilt.");
    }
    padded_values->packFrom(packed_values, launch_plan->second, run_stream);
}

StampedSanitizePaddedRaggedTail::StampedSanitizePaddedRaggedTail(
    std::shared_ptr<PaddedRaggedSequence> padded_values,
    std::vector<uint64_t> width_capacities,
    const Stream& stream)
    : padded_values(std::move(padded_values)),
      width_capacities(std::move(width_capacities)),
      stream(stream) {
    if (!this->padded_values) {
        throw std::invalid_argument("StampedSanitizePaddedRaggedTail requires a padded value.");
    }

    const PaddedRaggedSequencePlan& structural_plan = this->padded_values->getPlan();
    const Tensor row_offsets = this->padded_values->getRowOffsets();
    const Tensor storage = this->padded_values->getPaddedValuesStorage();
    if (structural_plan.batchSize == 0 || structural_plan.channels == 0 || structural_plan.maxValuesPerRow == 0) {
        throw std::invalid_argument("StampedSanitizePaddedRaggedTail received invalid static padded geometry.");
    }
    if (!storage.isInitialized() || storage.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU ||
        row_offsets.getPlacement() != storage.getPlacement() ||
        stream.getGpuNum() != storage.getPlacement().getDeviceNum()) {
        throw std::invalid_argument(
            "StampedSanitizePaddedRaggedTail requires initialized padded storage, offsets, and stream on one GPU.");
    }
    if (storage.getDataType() != structural_plan.valuesDataType ||
        row_offsets.getDataType() != structural_plan.offsetsDataType ||
        row_offsets.getDimensions() != std::vector<uint64_t>({structural_plan.batchSize + 1}) ||
        !storage.isDenseContiguous() || !row_offsets.isDenseContiguous()) {
        throw std::invalid_argument("StampedSanitizePaddedRaggedTail padded storage does not match its static plan.");
    }

    std::sort(this->width_capacities.begin(), this->width_capacities.end());
    this->width_capacities.erase(
        std::unique(this->width_capacities.begin(), this->width_capacities.end()), this->width_capacities.end());
    if (this->width_capacities.empty() || this->width_capacities.front() == 0 ||
        this->width_capacities.back() < structural_plan.maxValuesPerRow) {
        throw std::invalid_argument(
            "StampedSanitizePaddedRaggedTail requires a complete positive placement-time width family.");
    }
    if (structural_plan.widthCapacity != 0 &&
        !std::binary_search(this->width_capacities.begin(), this->width_capacities.end(), structural_plan.widthCapacity)) {
        throw std::invalid_argument(
            "StampedSanitizePaddedRaggedTail current selected width is outside its placement-time family.");
    }

    launch_plan_by_width.reserve(this->width_capacities.size());
    for (uint64_t width_capacity : this->width_capacities) {
        // Validates that this stamped width fits the one retained allocation;
        // only the immutable launch plan is retained by the sanitation stage.
        (void)this->padded_values->paddedDimensionsForWidth(width_capacity);
        PaddedRaggedTailZeroLaunchPlan plan = preparePaddedRaggedTailZeroLaunchPlan(
            structural_plan.batchSize,
            structural_plan.channels,
            width_capacity,
            structural_plan.valuesDataType,
            structural_plan.offsetsDataType);
        const bool inserted = launch_plan_by_width.emplace(width_capacity, std::move(plan)).second;
        if (!inserted) {
            throw std::logic_error("StampedSanitizePaddedRaggedTail width family contains a duplicate.");
        }
    }
}

uint32_t StampedSanitizePaddedRaggedTail::gpuNum() const {
    return padded_values->getPaddedValuesStorage().getPlacement().getDeviceNum();
}

void StampedSanitizePaddedRaggedTail::runOn(Stream& run_stream) const {
    if (run_stream.getGpuNum() != static_cast<int32_t>(gpuNum())) {
        throw std::runtime_error("Padded ragged tail sanitation stream GPU does not match tensor placement.");
    }

    const uint64_t width_capacity = padded_values->getPlan().widthCapacity;
    if (width_capacity == 0) {
        return;
    }
    const auto plan_it = launch_plan_by_width.find(width_capacity);
    if (plan_it == launch_plan_by_width.end()) {
        throw std::runtime_error(
            "StampedSanitizePaddedRaggedTail runtime selected W outside its placement-time family.");
    }

    Tensor storage = padded_values->getPaddedValuesStorage();
    const Tensor row_offsets = padded_values->getRowOffsets();
    launchZeroPaddedRaggedSequenceTail(storage, row_offsets, plan_it->second, run_stream);
}

StampedPaddedRaggedUnpack::StampedPaddedRaggedUnpack(CompiledPaddedRaggedSequenceLayout layout,
                                                     std::vector<uint64_t> width_capacities,
                                                     std::shared_ptr<PaddedRaggedSequence> padded_values,
                                                     Tensor packed_values,
                                                     const Stream& stream)
    : layout(std::move(layout)),
      width_capacities(std::move(width_capacities)),
      padded_values(std::move(padded_values)),
      packed_values(std::move(packed_values)),
      stream(stream) {
    if (!this->padded_values) {
        throw std::runtime_error("StampedPaddedRaggedUnpack requires a padded source.");
    }
    validatePaddedLayoutMatches(*this->padded_values, this->layout, "unpack source");
    if (this->packed_values.getDataType() != this->layout.values_dtype ||
        this->packed_values.getDimensions() !=
            std::vector<uint64_t>({this->layout.max_total_values, this->layout.channels}) ||
        this->packed_values.getPlacement() != this->padded_values->getPaddedValuesStorage().getPlacement() ||
        !this->packed_values.isDenseContiguous()) {
        throw std::runtime_error(
            "StampedPaddedRaggedUnpack packed destination must be a dense tensor matching its compiled representation.");
    }
    if (this->width_capacities.empty() || this->width_capacities.back() < this->layout.max_values_per_row) {
        throw std::runtime_error("StampedPaddedRaggedUnpack requires a complete placement-time width family.");
    }

    for (const uint64_t width_capacity : this->width_capacities) {
        if (width_capacity == 0 || width_capacity > this->layout.max_values_per_row) {
            throw std::runtime_error("StampedPaddedRaggedUnpack width family contains an invalid capacity.");
        }
        const auto [it, inserted] = launch_plan_by_width.emplace(
            width_capacity,
            preparePaddedRaggedUnpackLaunchPlan(this->layout.batch_size,
                                                this->layout.max_total_values,
                                                this->layout.channels,
                                                width_capacity,
                                                this->layout.values_dtype,
                                                this->layout.offset_dtype));
        if (!inserted) {
            throw std::runtime_error("StampedPaddedRaggedUnpack width family contains duplicate capacities.");
        }
        (void)it;
    }
}

void StampedPaddedRaggedUnpack::run() { runOn(stream); }

void StampedPaddedRaggedUnpack::runOn(Stream& run_stream) const {
    if (run_stream.getGpuNum() != packed_values.getPlacement().getDeviceNum()) {
        throw std::runtime_error("Padded ragged unpack stream GPU does not match tensor placement.");
    }
    const uint64_t width_capacity = padded_values->getPlan().widthCapacity;
    if (width_capacity == 0) {
        return;
    }
    const auto launch_plan = launch_plan_by_width.find(width_capacity);
    if (launch_plan == launch_plan_by_width.end()) {
        throw std::runtime_error("StampedPaddedRaggedUnpack selected a width whose CUDA launch plan was not prebuilt.");
    }
    padded_values->unpackTo(packed_values, launch_plan->second, run_stream);
}

StampedPaddedRaggedPointwise::StampedPaddedRaggedPointwise(
    std::shared_ptr<CompiledEquation> compiled,
    std::vector<std::string> input_names,
    std::vector<PaddedRaggedPointwiseInputAccess> input_access,
    std::vector<RuntimeInputValue> static_inputs,
    std::vector<std::shared_ptr<PaddedRaggedSequence>> padded_inputs,
    std::vector<std::shared_ptr<PaddedRaggedSequence>> padded_outputs,
    std::vector<uint64_t> width_capacities,
    const Stream& stream)
    : compiled(std::move(compiled)),
      input_names(std::move(input_names)),
      static_inputs(std::move(static_inputs)),
      padded_inputs(std::move(padded_inputs)),
      padded_outputs(std::move(padded_outputs)),
      stream(stream) {
    if (!this->compiled || this->padded_outputs.empty() || this->input_names.size() != this->compiled->numInputs() ||
        input_access.size() != this->compiled->numInputs() ||
        this->static_inputs.size() != this->compiled->numInputs() ||
        this->padded_inputs.size() != this->compiled->numInputs()) {
        throw std::invalid_argument("StampedPaddedRaggedPointwise received inconsistent compiled/input metadata.");
    }
    // The kernel reads a static tensor input as in[channel] or in[0]: it must be dense.
    for (size_t i = 0; i < this->static_inputs.size(); ++i) {
        const RuntimeInputValue& input = this->static_inputs[i];
        const bool strided = (std::holds_alternative<Tensor>(input) && !std::get<Tensor>(input).isDenseContiguous()) ||
                             (std::holds_alternative<StridedSpan>(input) && !std::get<StridedSpan>(input).isDenseContiguous());
        if (!this->padded_inputs[i] && strided) {
            throw std::invalid_argument("StampedPaddedRaggedPointwise static input " + std::to_string(i) +
                                        " is a strided view; the padded pointwise kernel reads dense storage.");
        }
    }
    const auto first_input_it = std::find_if(
        this->padded_inputs.begin(), this->padded_inputs.end(), [](const auto& value) { return value != nullptr; });
    if (first_input_it == this->padded_inputs.end()) {
        throw std::invalid_argument("StampedPaddedRaggedPointwise requires at least one padded value input.");
    }
    if (width_capacities.empty()) {
        throw std::invalid_argument("StampedPaddedRaggedPointwise requires a non-empty placement-time width family.");
    }
    std::sort(width_capacities.begin(), width_capacities.end());
    width_capacities.erase(std::unique(width_capacities.begin(), width_capacities.end()), width_capacities.end());
    if (width_capacities.front() == 0) {
        throw std::invalid_argument("StampedPaddedRaggedPointwise width family must contain only positive capacities.");
    }

    const PaddedRaggedSequencePlan& structural_plan = (*first_input_it)->getPlan();
    for (uint64_t width_capacity : width_capacities) {
        const uint64_t physical_numel = t7r5CheckedMul(
            t7r5CheckedMul(structural_plan.batchSize, structural_plan.channels, "T8B padded pointwise B*C"),
            width_capacity,
            "T8B padded pointwise B*C*W");
        if (physical_numel == 0 || physical_numel > UINT32_MAX) {
            throw std::invalid_argument(
                "StampedPaddedRaggedPointwise placement-time physical element count must fit uint32_t.");
        }

        // The kernel covers the width-W batch, the first B*C*W elements of each padded value's retained storage (it
        // derives W from that count), so every invocation binds the whole storage and differs only in the count.
        std::vector<RuntimeInputValue> invocation_inputs = this->static_inputs;
        for (size_t i = 0; i < this->padded_inputs.size(); ++i) {
            if (this->padded_inputs[i]) {
                invocation_inputs[i] = this->padded_inputs[i]->paddedValuesForWidth(width_capacity).tensor;
            }
        }
        std::vector<Tensor> invocation_outputs;
        invocation_outputs.reserve(this->padded_outputs.size());
        for (const auto& output : this->padded_outputs) {
            if (!output) {
                throw std::invalid_argument("StampedPaddedRaggedPointwise received a null padded output.");
            }
            invocation_outputs.push_back(output->paddedValuesForWidth(width_capacity).tensor);
        }
        auto invocation = std::make_shared<StampedEquation>(this->compiled,
                                                            this->input_names,
                                                            std::move(invocation_inputs),
                                                            std::move(invocation_outputs),
                                                            this->stream,
                                                            physical_numel);
        const bool inserted = invocation_by_width.emplace(width_capacity, std::move(invocation)).second;
        if (!inserted) {
            throw std::logic_error("StampedPaddedRaggedPointwise placement-time width family contains a duplicate.");
        }
    }
}

uint32_t StampedPaddedRaggedPointwise::gpuNum() const {
    if (!padded_outputs.empty() && padded_outputs.front() && padded_outputs.front()->hasValueStorage()) {
        return padded_outputs.front()->getPaddedValuesStorage().getPlacement().getDeviceNum();
    }
    for (const auto& input : padded_inputs) {
        if (input && input->hasValueStorage()) {
            return input->getPaddedValuesStorage().getPlacement().getDeviceNum();
        }
    }
    throw std::runtime_error("StampedPaddedRaggedPointwise has no GPU storage.");
}

bool StampedPaddedRaggedPointwise::requiresRuntimeScalars() const {
    if (!compiled) {
        return false;
    }
    return std::find(compiled->input_kinds.begin(), compiled->input_kinds.end(), NamedInput::Kind::RuntimeScalarFp32) !=
           compiled->input_kinds.end();
}

std::unordered_set<std::string> StampedPaddedRaggedPointwise::runtimeScalarNames() const {
    std::unordered_set<std::string> names;
    if (!compiled) {
        return names;
    }
    if (compiled->input_kinds.size() != input_names.size()) {
        throw std::runtime_error("StampedPaddedRaggedPointwise compiled input metadata is inconsistent.");
    }
    for (size_t i = 0; i < compiled->input_kinds.size(); ++i) {
        if (compiled->input_kinds[i] == NamedInput::Kind::RuntimeScalarFp32) {
            names.insert(input_names[i]);
        }
    }
    return names;
}

const StampedEquation& StampedPaddedRaggedPointwise::currentInvocationForCapture() const {
    const PaddedRaggedSequence* source = nullptr;
    for (const auto& input : padded_inputs) {
        if (input) {
            source = input.get();
            break;
        }
    }
    if (source == nullptr || source->getPlan().widthCapacity == 0) {
        throw std::runtime_error(
            "Conditional capture of a padded-ragged pointwise stage requires a non-empty selected width.");
    }
    auto it = invocation_by_width.find(source->getPlan().widthCapacity);
    if (it == invocation_by_width.end() || !it->second) {
        throw std::runtime_error(
            "Conditional capture selected a padded-ragged pointwise width that was not pre-stamped.");
    }
    return *it->second;
}

void StampedPaddedRaggedPointwise::run() { runOn(stream); }

void StampedPaddedRaggedPointwise::runOn(Stream& run_stream) const { runOn(run_stream, {}); }

void StampedPaddedRaggedPointwise::runOn(
    Stream& run_stream,
    const std::unordered_map<std::string, float>& runtime_scalars) const {
    const PaddedRaggedSequence* source = nullptr;
    for (const auto& input : padded_inputs) {
        if (input) {
            source = input.get();
            break;
        }
    }
    if (source == nullptr) {
        throw std::runtime_error("Padded-ragged pointwise execution is missing its retained input.");
    }
    const PaddedRaggedSequencePlan& source_plan = source->getPlan();
    if (source_plan.widthCapacity == 0 && source_plan.activeValues != 0) {
        throw std::runtime_error("Padded-ragged pointwise width-0 input cannot contain active values.");
    }
    if (source_plan.widthCapacity != 0 &&
        source_plan.activeValues > t7r5CheckedMul(source_plan.batchSize,
                                                   source_plan.widthCapacity,
                                                   "T8B padded pointwise B*W active capacity")) {
        throw std::runtime_error(
            "Padded-ragged pointwise active_value_count exceeds B * selected_width_capacity.");
    }

    for (size_t i = 0; i < padded_inputs.size(); ++i) {
        if (!padded_inputs[i]) {
            continue;
        }
        const PaddedRaggedSequencePlan& plan = padded_inputs[i]->getPlan();
        if (plan.batchSize != source_plan.batchSize || plan.maxTotalValues != source_plan.maxTotalValues ||
            plan.maxValuesPerRow != source_plan.maxValuesPerRow || plan.channels != source_plan.channels ||
            plan.activeValues != source_plan.activeValues || plan.widthCapacity != source_plan.widthCapacity ||
            padded_inputs[i]->getRowOffsets() != source->getRowOffsets()) {
            throw std::runtime_error(
                "T8B padded-ragged pointwise inputs must share one row partition, channel width, active population, and selected W.");
        }
    }

    for (const auto& output : padded_outputs) {
        if (!output) {
            throw std::runtime_error("T8B padded-ragged pointwise output is missing its physical value.");
        }
        const PaddedRaggedSequencePlan& old_plan = output->getPlan();
        if (old_plan.batchSize != source_plan.batchSize || old_plan.maxTotalValues != source_plan.maxTotalValues ||
            old_plan.maxValuesPerRow != source_plan.maxValuesPerRow || old_plan.channels != source_plan.channels ||
            output->getRowOffsets() != source->getRowOffsets()) {
            throw std::runtime_error("T8B padded-ragged pointwise output does not preserve the input row partition/layout.");
        }
        PaddedRaggedSequencePlan output_plan = makeStructuralPaddedPlan(
            CompiledPaddedRaggedSequenceLayout{old_plan.valuesDataType,
                                               old_plan.offsetsDataType,
                                               old_plan.batchSize,
                                               old_plan.maxTotalValues,
                                               old_plan.maxValuesPerRow,
                                               old_plan.channels},
            source_plan.widthCapacity);
        output_plan.activeValues = source_plan.activeValues;
        output->reconfigure(std::move(output_plan));
    }

    if (source_plan.widthCapacity == 0) {
        const std::unordered_set<std::string> required_scalar_names = runtimeScalarNames();
        std::unordered_set<std::string> consumed_scalar_names;
        for (const std::string& name : required_scalar_names) {
            if (!runtime_scalars.contains(name)) {
                throw std::runtime_error(
                    "Missing value for runtime scalar in all-empty padded-ragged pointwise execution: " + name);
            }
            consumed_scalar_names.insert(name);
        }
        for (const auto& [name, _] : runtime_scalars) {
            if (!consumed_scalar_names.contains(name)) {
                throw std::runtime_error(
                    "Unexpected runtime scalar override for all-empty padded-ragged pointwise execution: " + name);
            }
        }
        return;
    }
    auto invocation_it = invocation_by_width.find(source_plan.widthCapacity);
    if (invocation_it == invocation_by_width.end() || !invocation_it->second) {
        throw std::runtime_error(
            "T8B padded-ragged pointwise selected a runtime W that was not pre-stamped at placement.");
    }
    if (runtime_scalars.empty()) {
        invocation_it->second->runOn(run_stream);
    } else {
        invocation_it->second->runOn(run_stream, runtime_scalars);
    }
}

StampedRaggedConv1dCausal::StampedRaggedConv1dCausal(std::shared_ptr<CompiledRaggedConv1dCausal> compiled,
                                                     std::shared_ptr<PaddedRaggedSequence> padded_input,
                                                     const Tensor& filter,
                                                     const Tensor& row_offsets,
                                                     std::shared_ptr<PaddedRaggedSequence> padded_output,
                                                     const Stream& stream)
    : compiled_ragged_conv1d_causal(std::move(compiled)),
      filter(filter),
      row_offsets(row_offsets),
      stream(stream),
      padded_forward_state(std::make_shared<RaggedConv1dPaddedForwardState>()) {
    if (!compiled_ragged_conv1d_causal) {
        throw std::runtime_error("StampedRaggedConv1dCausal requires a compiled descriptor.");
    }
    if (!padded_input || !padded_output) {
        throw std::runtime_error("StampedRaggedConv1dCausal requires padded input and output representations.");
    }
    if (filter.getDataType() != compiled_ragged_conv1d_causal->filter_dtype ||
        row_offsets.getDataType() != compiled_ragged_conv1d_causal->offset_dtype) {
        throw std::runtime_error("StampedRaggedConv1dCausal tensor dtypes do not match the compiled descriptor.");
    }
    if (!filter.isDenseContiguous() || !row_offsets.isDenseContiguous()) {
        throw std::runtime_error("Ragged causal Conv1D requires dense filter and offsets tensors.");
    }
    if (padded_input->getRowOffsets() != row_offsets || padded_output->getRowOffsets() != row_offsets) {
        throw std::runtime_error("T8A retained ragged Conv1D values must share the exact canonical offsets tensor.");
    }
    validatePaddedLayoutMatches(*padded_input, compiled_ragged_conv1d_causal->padded_input_layout, "Conv1D input");
    validatePaddedLayoutMatches(*padded_output, compiled_ragged_conv1d_causal->padded_output_layout, "Conv1D output");

    padded_forward_state->input_padded = std::move(padded_input);
    padded_forward_state->output_padded = std::move(padded_output);
    padded_forward_state->width_capacity_family =
        makeRaggedConv1dWidthCapacities(compiled_ragged_conv1d_causal->max_values_per_row);
    buildT7r5PlanFamily(*padded_forward_state, *compiled_ragged_conv1d_causal, filter, stream);
}

uint32_t StampedRaggedConv1dCausal::gpuNum() const {
    if (!padded_forward_state || !padded_forward_state->output_padded) {
        throw std::runtime_error("Ragged Conv1D is missing its padded output representation.");
    }
    return padded_forward_state->output_padded->getPaddedValuesStorage().getPlacement().getDeviceNum();
}

std::optional<uint64_t> StampedRaggedConv1dCausal::runtimeLogicalFlopCount(uint64_t valid_example_count) const {
    if (!compiled_ragged_conv1d_causal) {
        return std::nullopt;
    }
    const CompiledRaggedConv1dCausal& conv = *compiled_ragged_conv1d_causal;
    return runtimeLogicalRaggedConv1dFlops(row_offsets,
                                          conv.batch_size,
                                          conv.max_active_values,
                                          conv.input_channels,
                                          conv.output_channels,
                                          conv.kernel_width,
                                          conv.groups,
                                          "StampedRaggedConv1dCausal::runtimeLogicalFlopCount",
                                          valid_example_count);
}

std::optional<uint64_t> StampedRaggedConv1dCausal::runtimeLogicalByteCount(uint64_t valid_example_count) const noexcept {
    try {
        if (!compiled_ragged_conv1d_causal) {
            return std::nullopt;
        }
        const CompiledRaggedConv1dCausal& conv = *compiled_ragged_conv1d_causal;
        const std::optional<uint64_t> active_values =
            runtimeRaggedActiveValueCount(row_offsets, conv.batch_size, conv.max_active_values, valid_example_count);
        if (!active_values.has_value()) {
            return std::nullopt;
        }
        if (active_values.value() == 0) {
            return 0;
        }

        uint64_t bytes = logicalTensorBytesForElements(
            t7r5CheckedMul(active_values.value(), conv.input_channels, "RaggedConv1d forward input elements"),
            conv.input_dtype,
            "StampedRaggedConv1dCausal::runtimeLogicalByteCount input");
        const uint64_t filter_elements = logicalRaggedConv1dFilterElements(
            conv.input_channels, conv.output_channels, conv.kernel_width, conv.groups, "RaggedConv1d forward filter");
        bytes = raggedFlopCheckedAdd(
            bytes,
            logicalTensorBytesForElements(
                filter_elements, conv.filter_dtype, "StampedRaggedConv1dCausal::runtimeLogicalByteCount filter"),
            "StampedRaggedConv1dCausal::runtimeLogicalByteCount filter");
        bytes = raggedFlopCheckedAdd(
            bytes,
            logicalTensorBytesForElements(
                t7r5CheckedMul(active_values.value(), conv.output_channels, "RaggedConv1d forward output elements"),
                conv.output_dtype,
                "StampedRaggedConv1dCausal::runtimeLogicalByteCount output"),
            "StampedRaggedConv1dCausal::runtimeLogicalByteCount output");
        return bytes;
    } catch (...) {
        return std::nullopt;
    }
}

void StampedRaggedConv1dCausal::run() { runOn(stream); }

void StampedRaggedConv1dCausal::runOn(Stream& run_stream) const {
    if (run_stream != stream) {
        throw std::runtime_error(
            "StampedRaggedConv1dCausal must execute on the same Stream used for stamping because Thor assigns its "
            "operation-local cuDNN Frontend plan family to that stamping execution domain.");
    }
    if (run_stream.getGpuNum() != filter.getPlacement().getDeviceNum()) {
        throw std::runtime_error("Ragged causal Conv1D run stream does not match tensor placement.");
    }
    if (!padded_forward_state) {
        throw std::runtime_error("Ragged causal Conv1D is missing its padded runtime state.");
    }

    RaggedConv1dPaddedForwardState& state = *padded_forward_state;
    prepareT7r5OutputForRetainedInput(state, *compiled_ragged_conv1d_causal);

    const uint64_t width_capacity = state.input_padded->getPlan().widthCapacity;
    if (width_capacity == 0) {
        return;
    }

    std::shared_ptr<BuiltConvolution> built = t7r5PrebuiltConvolutionForWidth(state, width_capacity);
    const ConvolutionOperand padded_input = paddedConvolutionOperand(*state.input_padded, width_capacity);
    const ConvolutionOperand padded_output = paddedConvolutionOperand(*state.output_padded, width_capacity);
    StampedConvolution padded_convolution(state.dense_convolution,
                                          built,
                                          padded_input,
                                          state.filter_2d,
                                          padded_output,
                                          run_stream,
                                          state.cudnn_workspace);
    padded_convolution.runOn(run_stream);
}

void StampedRaggedConv1dCausal::privatizeScratchForGraphCapture() const {
    if (padded_forward_state) {
        padded_forward_state->cudnn_workspace.privatize("ragged_conv1d_padded_cudnn_forward_graph_capture");
    }
}

RaggedConv1dStageDiagnostic StampedRaggedConv1dCausal::diagnostic() const {
    RaggedConv1dStageDiagnostic out;
    if (!padded_forward_state) {
        return out;
    }
    const RaggedConv1dPaddedForwardState& state = *padded_forward_state;
    out.cudnn_workspace_bytes = state.cudnn_workspace_bytes;
    out.cudnn_workspace_state_id = state.cudnn_workspace.identity();
    out.width_capacity_count = state.width_capacity_family.size();
    out.prebuilt_cudnn_plan_count = state.prebuilt_convolutions.size();
    if (!state.input_padded || !state.output_padded) {
        return out;
    }
    const PaddedRaggedSequencePlan& input_plan = state.input_padded->getPlan();
    const PaddedRaggedSequencePlan& output_plan = state.output_padded->getPlan();
    out.active_values = input_plan.activeValues;
    out.selected_width_capacity = input_plan.widthCapacity;
    out.input_padded_value_bytes = input_plan.valueBytes;
    out.output_padded_value_bytes = output_plan.valueBytes;
    out.allocated_padded_value_bytes = state.input_padded->allocatedValueBytes() + state.output_padded->allocatedValueBytes();
    return out;
}

StampedRaggedConv1dCausalBackwardData::StampedRaggedConv1dCausalBackwardData(
    std::shared_ptr<CompiledRaggedConv1dCausalBackwardData> compiled,
    const Tensor& filter,
    std::shared_ptr<PaddedRaggedSequence> padded_grad_output,
    const Tensor& row_offsets,
    std::shared_ptr<PaddedRaggedSequence> padded_output,
    const Stream& stream)
    : compiled_ragged_conv1d_causal_backward_data(std::move(compiled)),
      filter(filter),
      row_offsets(row_offsets),
      stream(stream),
      padded_backward_data_state(std::make_shared<RaggedConv1dPaddedBackwardDataState>()) {
    if (!compiled_ragged_conv1d_causal_backward_data) {
        throw std::runtime_error("StampedRaggedConv1dCausalBackwardData requires a compiled descriptor.");
    }
    if (!padded_grad_output || !padded_output) {
        throw std::runtime_error("StampedRaggedConv1dCausalBackwardData requires padded dY and dX representations.");
    }
    if (filter.getDataType() != compiled_ragged_conv1d_causal_backward_data->filter_dtype ||
        row_offsets.getDataType() != compiled_ragged_conv1d_causal_backward_data->offset_dtype) {
        throw std::runtime_error("Ragged Conv1D backward-data tensor dtypes do not match the compiled descriptor.");
    }
    if (!filter.isDenseContiguous() || !row_offsets.isDenseContiguous()) {
        throw std::runtime_error("Ragged Conv1D backward-data requires dense filter and offsets tensors.");
    }
    if (padded_grad_output->getRowOffsets() != row_offsets || padded_output->getRowOffsets() != row_offsets) {
        throw std::runtime_error("T9A retained dY and dX must share the exact canonical offsets tensor.");
    }
    const TensorPlacement placement = padded_grad_output->getPaddedValuesStorage().getPlacement();
    if (placement.getMemDevice() != TensorPlacement::MemDevices::GPU ||
        padded_output->getPaddedValuesStorage().getPlacement() != placement || filter.getPlacement() != placement ||
        row_offsets.getPlacement() != placement || stream.getGpuNum() != placement.getDeviceNum()) {
        throw std::runtime_error("Ragged Conv1D backward-data tensors and stamping stream must share one GPU placement.");
    }
    validatePaddedLayoutMatches(*padded_grad_output,
                                compiled_ragged_conv1d_causal_backward_data->padded_grad_output_layout,
                                "dgrad dY");
    validatePaddedLayoutMatches(*padded_output,
                                compiled_ragged_conv1d_causal_backward_data->padded_output_layout,
                                "dgrad dX");

    RaggedConv1dPaddedBackwardDataState& state = *padded_backward_data_state;
    state.grad_output_padded = std::move(padded_grad_output);
    state.output_padded = std::move(padded_output);
    state.width_capacity_family =
        makeRaggedConv1dWidthCapacities(compiled_ragged_conv1d_causal_backward_data->max_values_per_row);
    if (state.width_capacity_family.empty()) {
        throw std::runtime_error("Ragged Conv1D dgrad requires a non-empty placement-time width family.");
    }
    buildT9aDgradPlanFamily(state, *compiled_ragged_conv1d_causal_backward_data, filter, stream);
}

uint32_t StampedRaggedConv1dCausalBackwardData::gpuNum() const {
    if (!padded_backward_data_state || !padded_backward_data_state->output_padded) {
        throw std::runtime_error("Ragged Conv1D dgrad is missing its padded dX representation.");
    }
    return padded_backward_data_state->output_padded->getPaddedValuesStorage().getPlacement().getDeviceNum();
}

std::optional<uint64_t> StampedRaggedConv1dCausalBackwardData::runtimeLogicalFlopCount(
    uint64_t valid_example_count) const {
    if (!compiled_ragged_conv1d_causal_backward_data) {
        return std::nullopt;
    }
    const CompiledRaggedConv1dCausalBackwardData& conv = *compiled_ragged_conv1d_causal_backward_data;
    return runtimeLogicalRaggedConv1dFlops(row_offsets,
                                          conv.batch_size,
                                          conv.max_active_values,
                                          conv.input_channels,
                                          conv.output_channels,
                                          conv.kernel_width,
                                          conv.groups,
                                          "StampedRaggedConv1dCausalBackwardData::runtimeLogicalFlopCount",
                                          valid_example_count);
}

std::optional<uint64_t> StampedRaggedConv1dCausalBackwardData::runtimeLogicalByteCount(
    uint64_t valid_example_count) const noexcept {
    try {
        if (!compiled_ragged_conv1d_causal_backward_data) {
            return std::nullopt;
        }
        const CompiledRaggedConv1dCausalBackwardData& conv = *compiled_ragged_conv1d_causal_backward_data;
        const std::optional<uint64_t> active_values =
            runtimeRaggedActiveValueCount(row_offsets, conv.batch_size, conv.max_active_values, valid_example_count);
        if (!active_values.has_value()) {
            return std::nullopt;
        }
        if (active_values.value() == 0) {
            return 0;
        }

        const uint64_t filter_elements = logicalRaggedConv1dFilterElements(
            conv.input_channels, conv.output_channels, conv.kernel_width, conv.groups, "RaggedConv1d dgrad filter");
        uint64_t bytes = logicalTensorBytesForElements(
            filter_elements, conv.filter_dtype, "StampedRaggedConv1dCausalBackwardData::runtimeLogicalByteCount filter");
        bytes = raggedFlopCheckedAdd(
            bytes,
            logicalTensorBytesForElements(
                t7r5CheckedMul(active_values.value(), conv.output_channels, "RaggedConv1d dgrad dY elements"),
                conv.grad_output_dtype,
                "StampedRaggedConv1dCausalBackwardData::runtimeLogicalByteCount dY"),
            "StampedRaggedConv1dCausalBackwardData::runtimeLogicalByteCount dY");
        bytes = raggedFlopCheckedAdd(
            bytes,
            logicalTensorBytesForElements(
                t7r5CheckedMul(active_values.value(), conv.input_channels, "RaggedConv1d dgrad dX elements"),
                conv.output_dtype,
                "StampedRaggedConv1dCausalBackwardData::runtimeLogicalByteCount dX"),
            "StampedRaggedConv1dCausalBackwardData::runtimeLogicalByteCount dX");
        return bytes;
    } catch (...) {
        return std::nullopt;
    }
}

void StampedRaggedConv1dCausalBackwardData::run() { runOn(stream); }

void StampedRaggedConv1dCausalBackwardData::runOn(Stream& run_stream) const {
    if (run_stream != stream) {
        throw std::runtime_error(
            "StampedRaggedConv1dCausalBackwardData must execute on the same Stream used for stamping because Thor "
            "assigns its operation-local cuDNN Frontend plan family to that stamping execution domain.");
    }
    if (run_stream.getGpuNum() != filter.getPlacement().getDeviceNum()) {
        throw std::runtime_error("Ragged Conv1D dgrad run stream does not match tensor placement.");
    }
    if (!padded_backward_data_state) {
        throw std::runtime_error("Ragged Conv1D dgrad is missing its padded runtime state.");
    }

    RaggedConv1dPaddedBackwardDataState& state = *padded_backward_data_state;
    prepareT9aDgradForRetainedGradOutput(state, *compiled_ragged_conv1d_causal_backward_data);
    const uint64_t width_capacity = state.grad_output_padded->getPlan().widthCapacity;
    if (width_capacity == 0) {
        return;
    }

    // PRS3 guarantees that this exact retained dY generation has already had
    // its selected inactive tail canonicalized to zero.
    std::shared_ptr<BuiltConvolution> built = t9aPrebuiltDgradForWidth(state, width_capacity);
    const ConvolutionOperand padded_dy = paddedConvolutionOperand(*state.grad_output_padded, width_capacity);
    const ConvolutionOperand padded_dx = paddedConvolutionOperand(*state.output_padded, width_capacity);
    StampedConvolutionBackward dgrad(state.dense_dgrad,
                                     built,
                                     state.filter_2d,
                                     padded_dy,
                                     padded_dx,
                                     run_stream,
                                     state.cudnn_workspace);
    dgrad.runOn(run_stream);
}

void StampedRaggedConv1dCausalBackwardData::privatizeScratchForGraphCapture() const {
    if (padded_backward_data_state) {
        padded_backward_data_state->cudnn_workspace.privatize("ragged_conv1d_padded_cudnn_backward_data_graph_capture");
    }
}

RaggedConv1dStageDiagnostic StampedRaggedConv1dCausalBackwardData::diagnostic() const {
    RaggedConv1dStageDiagnostic out;
    if (!padded_backward_data_state) {
        return out;
    }
    const RaggedConv1dPaddedBackwardDataState& state = *padded_backward_data_state;
    out.cudnn_workspace_bytes = state.cudnn_workspace_bytes;
    out.cudnn_workspace_state_id = state.cudnn_workspace.identity();
    out.width_capacity_count = state.width_capacity_family.size();
    out.prebuilt_cudnn_plan_count = state.prebuilt_dgrads.size();
    if (!state.grad_output_padded || !state.output_padded) {
        return out;
    }
    const PaddedRaggedSequencePlan& dy_plan = state.grad_output_padded->getPlan();
    const PaddedRaggedSequencePlan& dx_plan = state.output_padded->getPlan();
    out.active_values = dy_plan.activeValues;
    out.selected_width_capacity = dy_plan.widthCapacity;
    out.input_padded_value_bytes = dy_plan.valueBytes;
    out.output_padded_value_bytes = dx_plan.valueBytes;
    out.allocated_padded_value_bytes =
        state.grad_output_padded->allocatedValueBytes() + state.output_padded->allocatedValueBytes();
    return out;
}

StampedRaggedConv1dCausalBackwardFilter::StampedRaggedConv1dCausalBackwardFilter(
    std::shared_ptr<CompiledRaggedConv1dCausalBackwardFilter> compiled,
    std::shared_ptr<PaddedRaggedSequence> padded_input,
    std::shared_ptr<PaddedRaggedSequence> padded_grad_output,
    const Tensor& row_offsets,
    const Tensor& output,
    const Stream& stream)
    : compiled_ragged_conv1d_causal_backward_filter(std::move(compiled)),
      row_offsets(row_offsets), output(output), stream(stream),
      padded_backward_filter_state(std::make_shared<RaggedConv1dPaddedBackwardFilterState>()) {
    if (!compiled_ragged_conv1d_causal_backward_filter || !padded_input || !padded_grad_output) {
        throw std::runtime_error("StampedRaggedConv1dCausalBackwardFilter requires compiled X and dY representations.");
    }
    const auto& c = *compiled_ragged_conv1d_causal_backward_filter;
    if (c.groups == 0 || c.input_channels % c.groups != 0 || c.output_channels % c.groups != 0) {
        throw std::runtime_error("Ragged Conv1D backward-filter compiled descriptor has invalid grouped channel geometry.");
    }
    if (output.getDataType() != c.output_dtype || row_offsets.getDataType() != c.offset_dtype ||
        output.getDimensions() != std::vector<uint64_t>({c.output_channels, c.input_channels / c.groups, c.kernel_width})) {
        throw std::runtime_error("Ragged Conv1D backward-filter output/offset metadata does not match compiled descriptor.");
    }
    if (!output.isDenseContiguous() || !row_offsets.isDenseContiguous()) {
        throw std::runtime_error("Ragged Conv1D backward-filter requires dense dW and offsets tensors.");
    }
    if (padded_input->getRowOffsets() != row_offsets || padded_grad_output->getRowOffsets() != row_offsets) {
        throw std::runtime_error("T9B retained X and dY must share the exact canonical offsets tensor.");
    }
    validatePaddedLayoutMatches(*padded_input, c.padded_input_layout, "wgrad X");
    validatePaddedLayoutMatches(*padded_grad_output, c.padded_grad_output_layout, "wgrad dY");
    const TensorPlacement placement = output.getPlacement();
    if (placement.getMemDevice() != TensorPlacement::MemDevices::GPU ||
        padded_input->getPaddedValuesStorage().getPlacement() != placement ||
        padded_grad_output->getPaddedValuesStorage().getPlacement() != placement ||
        row_offsets.getPlacement() != placement || stream.getGpuNum() != placement.getDeviceNum()) {
        throw std::runtime_error("Ragged Conv1D backward-filter tensors and stamping stream must share one GPU placement.");
    }
    auto& state = *padded_backward_filter_state;
    state.input_padded = std::move(padded_input);
    state.grad_output_padded = std::move(padded_grad_output);
    state.width_capacity_family = makeRaggedConv1dWidthCapacities(c.max_values_per_row);
    if (state.width_capacity_family.empty()) throw std::runtime_error("Ragged Conv1D wgrad requires a non-empty width family.");
    buildT9bWgradPlanFamily(state, c, output, stream);
}

uint32_t StampedRaggedConv1dCausalBackwardFilter::gpuNum() const { return output.getPlacement().getDeviceNum(); }

std::optional<uint64_t> StampedRaggedConv1dCausalBackwardFilter::runtimeLogicalFlopCount(
    uint64_t valid_example_count) const {
    if (!compiled_ragged_conv1d_causal_backward_filter) {
        return std::nullopt;
    }
    const CompiledRaggedConv1dCausalBackwardFilter& conv = *compiled_ragged_conv1d_causal_backward_filter;
    return runtimeLogicalRaggedConv1dFlops(row_offsets,
                                          conv.batch_size,
                                          conv.max_active_values,
                                          conv.input_channels,
                                          conv.output_channels,
                                          conv.kernel_width,
                                          conv.groups,
                                          "StampedRaggedConv1dCausalBackwardFilter::runtimeLogicalFlopCount",
                                          valid_example_count);
}

std::optional<uint64_t> StampedRaggedConv1dCausalBackwardFilter::runtimeLogicalByteCount(
    uint64_t valid_example_count) const noexcept {
    try {
        if (!compiled_ragged_conv1d_causal_backward_filter) {
            return std::nullopt;
        }
        const CompiledRaggedConv1dCausalBackwardFilter& conv = *compiled_ragged_conv1d_causal_backward_filter;
        const std::optional<uint64_t> active_values =
            runtimeRaggedActiveValueCount(row_offsets, conv.batch_size, conv.max_active_values, valid_example_count);
        if (!active_values.has_value()) {
            return std::nullopt;
        }

        // dW is an authored fixed-size parameter-gradient result. As with the
        // LWA-4B1 dScale rule, an empty semantic prefix still produces the
        // zero gradient tensor, while X/dY reads disappear with the active
        // prefix. Physical padded retained buffers are deliberately excluded.
        const uint64_t filter_elements = logicalRaggedConv1dFilterElements(
            conv.input_channels, conv.output_channels, conv.kernel_width, conv.groups, "RaggedConv1d wgrad dW");
        uint64_t bytes = logicalTensorBytesForElements(
            filter_elements, conv.output_dtype, "StampedRaggedConv1dCausalBackwardFilter::runtimeLogicalByteCount dW");
        if (active_values.value() != 0) {
            bytes = raggedFlopCheckedAdd(
                bytes,
                logicalTensorBytesForElements(
                    t7r5CheckedMul(active_values.value(), conv.input_channels, "RaggedConv1d wgrad X elements"),
                    conv.input_dtype,
                    "StampedRaggedConv1dCausalBackwardFilter::runtimeLogicalByteCount X"),
                "StampedRaggedConv1dCausalBackwardFilter::runtimeLogicalByteCount X");
            bytes = raggedFlopCheckedAdd(
                bytes,
                logicalTensorBytesForElements(
                    t7r5CheckedMul(active_values.value(), conv.output_channels, "RaggedConv1d wgrad dY elements"),
                    conv.grad_output_dtype,
                    "StampedRaggedConv1dCausalBackwardFilter::runtimeLogicalByteCount dY"),
                "StampedRaggedConv1dCausalBackwardFilter::runtimeLogicalByteCount dY");
        }
        return bytes;
    } catch (...) {
        return std::nullopt;
    }
}

void StampedRaggedConv1dCausalBackwardFilter::run() { runOn(stream); }
void StampedRaggedConv1dCausalBackwardFilter::runOn(Stream& run_stream) const {
    if (run_stream != stream) {
        throw std::runtime_error(
            "StampedRaggedConv1dCausalBackwardFilter must execute on the same Stream used for stamping because Thor "
            "assigns its operation-local cuDNN Frontend plan family to that stamping execution domain.");
    }
    auto& state = *padded_backward_filter_state;
    prepareT9bWgradForRetainedInputs(state, *compiled_ragged_conv1d_causal_backward_filter);
    const uint64_t width = state.grad_output_padded->getPlan().widthCapacity;
    if (width == 0) {
        output.memsetAsync(run_stream, 0);
        return;
    }
    // PRS3 prepares both retained generations explicitly. Both are required:
    // IEEE 0 * NaN is NaN, so zero dY alone cannot make an undefined X tail safe.
    const ConvolutionOperand x = paddedConvolutionOperand(*state.input_padded, width);
    const ConvolutionOperand dy = paddedConvolutionOperand(*state.grad_output_padded, width);
    Tensor dw = output;
    const auto& c = *compiled_ragged_conv1d_causal_backward_filter;
    dw.reshape({c.output_channels, c.input_channels / c.groups, 1, c.kernel_width});
    StampedConvolutionBackward wgrad(state.dense_wgrad, t9bPrebuiltWgradForWidth(state, width), x, dy, dw,
                                     run_stream, state.cudnn_workspace);
    wgrad.runOn(run_stream);
}

void StampedRaggedConv1dCausalBackwardFilter::privatizeScratchForGraphCapture() const {
    if (padded_backward_filter_state) {
        padded_backward_filter_state->cudnn_workspace.privatize("ragged_conv1d_padded_cudnn_backward_filter_graph_capture");
    }
}

RaggedConv1dStageDiagnostic StampedRaggedConv1dCausalBackwardFilter::diagnostic() const {
    RaggedConv1dStageDiagnostic out;
    if (!padded_backward_filter_state) return out;
    const auto& state = *padded_backward_filter_state;
    out.cudnn_workspace_bytes = state.cudnn_workspace_bytes;
    out.cudnn_workspace_state_id = state.cudnn_workspace.identity();
    out.width_capacity_count = state.width_capacity_family.size();
    out.prebuilt_cudnn_plan_count = state.prebuilt_wgrads.size();
    if (!state.input_padded || !state.grad_output_padded) return out;
    const auto& plan = state.grad_output_padded->getPlan();
    out.active_values = plan.activeValues;
    out.selected_width_capacity = plan.widthCapacity;
    out.input_padded_value_bytes = state.input_padded->getPlan().valueBytes + plan.valueBytes;
    out.output_padded_value_bytes = 0;
    out.allocated_padded_value_bytes =
        state.input_padded->allocatedValueBytes() + state.grad_output_padded->allocatedValueBytes();
    return out;
}

StampedScan::StampedScan(std::shared_ptr<CompiledScan> compiled,
                         const Tensor& input,
                         const Tensor& output,
                         const Stream& stream,
                         std::optional<Tensor> segment_offsets,
                         std::optional<Tensor> value_output)
    : compiled_scan(std::move(compiled)),
      input(input),
      output(output),
      value_output(value_output.value_or(Tensor())),
      segment_offsets(std::move(segment_offsets)),
      has_value_output(value_output.has_value()),
      stream(stream) {
    if (!compiled_scan) {
        throw std::runtime_error("StampedScan requires a compiled scan descriptor.");
    }
    if (input.getDataType() != compiled_scan->input_dtype || output.getDataType() != compiled_scan->output_dtype) {
        throw std::runtime_error("StampedScan tensor dtypes do not match the compiled scan descriptor.");
    }
    const bool arg_scan = isArgScanOp(compiled_scan->op);
    if (arg_scan) {
        if (output.getDataType() != DataType::UINT32) {
            throw std::runtime_error("Expression arg scan output dtype must be UINT32.");
        }
        if (has_value_output) {
            if (value_output.value().getDataType() != input.getDataType()) {
                throw std::runtime_error("Expression paired arg scan value output dtype must match input dtype.");
            }
            if (value_output.value().getPlacement() != input.getPlacement()) {
                throw std::runtime_error("Expression paired arg scan value output must be on the same GPU placement as input.");
            }
            if (value_output.value().getDimensions() != input.getDimensions()) {
                throw std::runtime_error("Expression paired arg scan value output shape must match input shape.");
            }
        }
    }
    if (input.getPlacement() != output.getPlacement()) {
        throw std::runtime_error("Expression scan input and output must be on the same GPU placement.");
    }
    if (input.getDimensions() != output.getDimensions()) {
        throw std::runtime_error("Expression scan output shape must match input shape.");
    }
    if (compiled_scan->segmented_by_offsets != this->segment_offsets.has_value()) {
        throw std::runtime_error("StampedScan segmented-offset input does not match the compiled scan descriptor.");
    }

    const std::vector<uint64_t> dims = input.getDimensions();
    checkedFinalScanAxis(dims, compiled_scan->axis);

    // Thor's scan kernel; its constructor refuses what it does not take (SegmentedScan.h).
    const SegmentedScanOp op = segmentedScanOpFor(compiled_scan->op);
    const SegmentedScanMode mode = segmentedScanModeFor(compiled_scan->mode);
    const SegmentedScanDirection direction = segmentedScanDirectionFor(compiled_scan->reverse);
    if (compiled_scan->segmented_by_offsets) {
        const Tensor& offsets = this->segment_offsets.value();
        if (!compiled_scan->offset_dtype.has_value() || offsets.getDataType() != compiled_scan->offset_dtype.value()) {
            throw std::runtime_error("StampedScan segment-offset dtype does not match the compiled scan descriptor.");
        }
        if (offsets.getPlacement() != input.getPlacement()) {
            throw std::runtime_error("Expression segmented_scan input and offsets must be on the same GPU placement.");
        }
        const std::vector<uint64_t> offset_dims = offsets.getDimensions();
        if (offset_dims.size() != 1 || offset_dims[0] == 0) {
            throw std::runtime_error("Expression segmented_scan offsets must be a non-empty rank-1 tensor of shape [num_segments + 1].");
        }
        segmented_scan = std::make_shared<const SegmentedScan>(op, mode, direction, input, output, offsets, value_output);
    } else {
        const uint64_t row_length = dims.empty() ? input.getTotalNumElements() : dims.back();
        segmented_scan = std::make_shared<const SegmentedScan>(op, mode, direction, input, output, row_length, value_output);
    }
}

std::optional<uint64_t> StampedScan::runtimeLogicalElementCount(uint64_t valid_example_count) const noexcept {
    try {
        if (!compiled_scan || !compiled_scan->segmented_by_offsets || !segment_offsets.has_value()) {
            return std::nullopt;
        }
        const std::vector<uint64_t> offset_dims = segment_offsets->getDimensions();
        if (offset_dims.size() != 1 || offset_dims[0] < 2) {
            return std::nullopt;
        }
        const uint64_t batch_size = offset_dims[0] - 1;
        return runtimeRaggedActiveValueCount(
            segment_offsets.value(), batch_size, input.getTotalNumElements(), valid_example_count);
    } catch (...) {
        return std::nullopt;
    }
}

std::optional<uint64_t> StampedScan::runtimeLogicalFlopCount(uint64_t valid_example_count) const {
    return runtimeLogicalElementCount(valid_example_count);
}

std::optional<uint64_t> StampedScan::runtimeLogicalByteCount(uint64_t valid_example_count) const noexcept {
    try {
        const std::optional<uint64_t> active_elements = runtimeLogicalElementCount(valid_example_count);
        if (!active_elements.has_value()) {
            return std::nullopt;
        }
        if (active_elements.value() == 0) {
            return 0;
        }
        uint64_t bytes = logicalTensorBytesForActiveElements(
            active_elements.value(), input, "StampedScan::runtimeLogicalByteCount input");
        bytes = raggedFlopCheckedAdd(
            bytes,
            logicalTensorBytesForActiveElements(
                active_elements.value(), output, "StampedScan::runtimeLogicalByteCount output"),
            "StampedScan::runtimeLogicalByteCount");
        if (has_value_output) {
            bytes = raggedFlopCheckedAdd(
                bytes,
                logicalTensorBytesForActiveElements(
                    active_elements.value(), value_output, "StampedScan::runtimeLogicalByteCount value output"),
                "StampedScan::runtimeLogicalByteCount");
        }
        return bytes;
    } catch (...) {
        return std::nullopt;
    }
}

void StampedScan::run() { runOn(stream); }

void StampedScan::runOn(Stream& run_stream) const { segmented_scan->runOn(run_stream); }

StampedSoftmax::StampedSoftmax(std::shared_ptr<CompiledSoftmax> compiled,
                               std::unique_ptr<BuiltSoftmax> built,
                               const Tensor& input,
                               const Tensor& output,
                               const Stream& stream)
    : compiled_softmax(std::move(compiled)), built_softmax(std::move(built)), input(input), output(output), stream(stream) {
    if (!compiled_softmax || !built_softmax || compiled_softmax->isRagged() || compiled_softmax->backward) {
        throw std::runtime_error("Dense StampedSoftmax requires a dense forward compiled/built payload.");
    }
    THOR_THROW_IF_FALSE(input.getDataType() == compiled_softmax->input_dtype);
    THOR_THROW_IF_FALSE(output.getDataType() == compiled_softmax->output_dtype);
    // The legacy cuDNN descriptors are built with dense strides (that API has no 16-byte pointer
    // contract, so only density is required).
    if (!input.isDenseContiguous() || !output.isDenseContiguous()) {
        throw std::invalid_argument("cuDNN Softmax input and output must be dense: their descriptors use dense strides.");
    }
}

StampedSoftmax::StampedSoftmax(std::shared_ptr<CompiledSoftmax> compiled,
                               CudnnRaggedSoftmaxExecutionState prepared_ragged_state,
                               const Tensor& input,
                               const Tensor& output,
                               const Tensor& offsets,
                               const Stream& stream)
    : compiled_softmax(std::move(compiled)),
      built_softmax(nullptr),
      ragged_state(std::move(prepared_ragged_state)),
      input(input),
      row_partition_offsets(offsets),
      output(output),
      stream(stream) {
    if (!compiled_softmax || !compiled_softmax->isRagged() || compiled_softmax->backward) {
        throw std::runtime_error("Ragged StampedSoftmax forward requires a ragged forward compiled payload.");
    }
    THOR_THROW_IF_FALSE(input.getDataType() == compiled_softmax->input_dtype);
    THOR_THROW_IF_FALSE(output.getDataType() == compiled_softmax->output_dtype);
}

StampedSoftmax::StampedSoftmax(std::shared_ptr<CompiledSoftmax> compiled,
                               CudnnRaggedSoftmaxExecutionState prepared_ragged_state,
                               const Tensor& y,
                               const Tensor& dy,
                               const Tensor& dx,
                               const Tensor& offsets,
                               const Stream& stream)
    : compiled_softmax(std::move(compiled)),
      built_softmax(nullptr),
      ragged_state(std::move(prepared_ragged_state)),
      input(y),
      grad_output(dy),
      row_partition_offsets(offsets),
      output(dx),
      stream(stream) {
    if (!compiled_softmax || !compiled_softmax->isRagged() || !compiled_softmax->backward) {
        throw std::runtime_error("Ragged StampedSoftmax backward requires a ragged backward compiled payload.");
    }
    THOR_THROW_IF_FALSE(y.getDataType() == compiled_softmax->input_dtype);
    THOR_THROW_IF_FALSE(dy.getDataType() == compiled_softmax->input_dtype);
    THOR_THROW_IF_FALSE(dx.getDataType() == compiled_softmax->output_dtype);
}

std::optional<uint64_t> StampedSoftmax::runtimeLogicalFlopCount(uint64_t valid_example_count) const {
    if (!compiled_softmax || !compiled_softmax->isRagged() || !row_partition_offsets.has_value() ||
        compiled_softmax->ragged_batch_size == 0 || compiled_softmax->ragged_elements_per_value == 0) {
        return std::nullopt;
    }
    const std::optional<uint64_t> active_values = runtimeRaggedActiveValueCount(
        row_partition_offsets.value(),
        compiled_softmax->ragged_batch_size,
        compiled_softmax->ragged_max_active_values,
        valid_example_count);
    if (!active_values.has_value()) {
        return std::nullopt;
    }
    const uint64_t active_elements = raggedFlopCheckedMul(
        active_values.value(), compiled_softmax->ragged_elements_per_value, "StampedSoftmax::runtimeLogicalFlopCount");
    return raggedFlopCheckedMul(active_elements, 5, "StampedSoftmax::runtimeLogicalFlopCount");
}

std::optional<uint64_t> StampedSoftmax::runtimeLogicalByteCount(uint64_t valid_example_count) const noexcept {
    try {
        if (!compiled_softmax || !compiled_softmax->isRagged() || !row_partition_offsets.has_value() ||
            compiled_softmax->ragged_batch_size == 0 || compiled_softmax->ragged_elements_per_value == 0) {
            return std::nullopt;
        }
        const std::optional<uint64_t> active_values = runtimeRaggedActiveValueCount(
            row_partition_offsets.value(),
            compiled_softmax->ragged_batch_size,
            compiled_softmax->ragged_max_active_values,
            valid_example_count);
        if (!active_values.has_value()) {
            return std::nullopt;
        }
        const uint64_t active_elements = raggedFlopCheckedMul(
            active_values.value(), compiled_softmax->ragged_elements_per_value, "StampedSoftmax::runtimeLogicalByteCount");
        if (active_elements == 0) {
            return 0;
        }
        uint64_t bytes = logicalTensorBytesForActiveElements(
            active_elements, input, "StampedSoftmax::runtimeLogicalByteCount input");
        if (compiled_softmax->backward) {
            if (!grad_output.has_value()) {
                return std::nullopt;
            }
            bytes = raggedFlopCheckedAdd(
                bytes,
                logicalTensorBytesForActiveElements(
                    active_elements, grad_output.value(), "StampedSoftmax::runtimeLogicalByteCount grad output"),
                "StampedSoftmax::runtimeLogicalByteCount");
        }
        bytes = raggedFlopCheckedAdd(
            bytes,
            logicalTensorBytesForActiveElements(
                active_elements, output, "StampedSoftmax::runtimeLogicalByteCount output"),
            "StampedSoftmax::runtimeLogicalByteCount");
        return bytes;
    } catch (...) {
        return std::nullopt;
    }
}

void StampedSoftmax::run() { runOn(stream); }

void StampedSoftmax::runOn(Stream& run_stream) const {
    if (compiled_softmax->isRagged()) {
        if (!ragged_state.has_value() || !row_partition_offsets.has_value()) {
            throw std::runtime_error("Ragged StampedSoftmax is missing prepared execution state or row partition offsets.");
        }
        RowPartitionRuntime row_partition = RowPartitionRuntime::fromHostStateCarrier(
            row_partition_offsets.value(),
            compiled_softmax->ragged_batch_size,
            compiled_softmax->ragged_max_active_values);
        const uint64_t active_values = row_partition.requireHostActiveValueCount();
        if (compiled_softmax->backward) {
            if (!grad_output.has_value()) {
                throw std::runtime_error("Ragged StampedSoftmax backward is missing dY.");
            }
            CudnnRaggedSoftmax::instance().backward(ragged_state.value(),
                                                     {.y = input,
                                                      .dy = grad_output.value(),
                                                      .dx = output,
                                                      .activeValueCount = active_values},
                                                     run_stream);
        } else {
            CudnnRaggedSoftmax::instance().forward(ragged_state.value(),
                                                    {.x = input, .y = output, .activeValueCount = active_values},
                                                    run_stream);
        }
        return;
    }

    CUDNN_CHECK(cudnnSoftmaxForward(run_stream.getCudnnHandle(),
                                    compiled_softmax->algorithm,
                                    compiled_softmax->mode,
                                    alpha,
                                    built_softmax->x_desc,
                                    input.getMemPtr(),
                                    beta,
                                    built_softmax->y_desc,
                                    (void*)output.getMemPtr()));
}

static CudnnFrontendConvolutionOwnershipDiagnostic convolutionOwnershipDiagnostic(
    const std::shared_ptr<BuiltConvolution>& built,
    const StageScratch& workspace) {
    if (!built || !built->frontend_plan.has_value()) {
        throw std::runtime_error("Convolution ownership diagnostic requires a prepared local cuDNN Frontend executable.");
    }
    CudnnFrontendConvolutionOwnershipDiagnostic diagnostic;
    diagnostic.selection = built->frontend_plan->selection();
    diagnostic.executable_id = built->frontend_plan->executableId();
    diagnostic.workspace_bytes = built->workspace_bytes;
    diagnostic.workspace_id = workspace.identity();
    diagnostic.workspace_scratch_stream_id = workspace.leaseStreamId();
    return diagnostic;
}

StampedConvolution::StampedConvolution(std::shared_ptr<CompiledConvolution> compiled,
                                       std::shared_ptr<BuiltConvolution> built,
                                       const ConvolutionOperand& input,
                                       const ConvolutionOperand& filter,
                                       const ConvolutionOperand& output,
                                       const Stream& stream,
                                       StageScratch workspace)
    : compiled_convolution(std::move(compiled)),
      built_convolution(std::move(built)),
      input(input),
      filter(filter),
      output(output),
      stream(stream),
      workspace(std::move(workspace)) {
    const char* operation = compiled_convolution && compiled_convolution->is_3d ? "CONV3D forward" : "CONV2D forward";
    requireCudnnContractOperand(input, operation, "input");
    requireCudnnContractOperand(filter, operation, "filter");
    requireCudnnContractOperand(output, operation, "output");
}

CudnnFrontendConvolutionOwnershipDiagnostic StampedConvolution::ownershipDiagnostic() const {
    return convolutionOwnershipDiagnostic(built_convolution, workspace);
}

void StampedConvolution::run() { runOn(stream); }

void StampedConvolution::runOn(Stream& run_stream) const {
    if (!built_convolution) {
        throw std::runtime_error("StampedConvolution missing built convolution payload.");
    }
    if (run_stream != stream) {
        throw std::runtime_error(
            "StampedConvolution must execute on the same Stream used for stamping because Thor assigns its "
            "operation-local cuDNN Frontend plan to that stamping execution domain.");
    }

    if (built_convolution->use_cudnn_frontend) {
        std::unordered_map<int64_t, void*> tensor_pack;
        tensor_pack[CUDNN_FRONTEND_CONV_X_UID] = input.address();
        tensor_pack[CUDNN_FRONTEND_CONV_W_UID] = filter.address();
        tensor_pack[CUDNN_FRONTEND_CONV_Y_UID] = output.address();
        executeFrontendConvolutionGraph(
            *built_convolution, run_stream, tensor_pack, workspace, compiled_convolution->is_3d ? "CONV3D forward" : "CONV2D forward");
        return;
    }

    throw std::runtime_error("StampedConvolution received non-frontend convolution payload unexpectedly.");
}

StampedConvolutionBackward::StampedConvolutionBackward(std::shared_ptr<CompiledConvolutionBackward> compiled,
                                                       std::shared_ptr<BuiltConvolution> built,
                                                       const ConvolutionOperand& input,
                                                       const ConvolutionOperand& grad_output,
                                                       const ConvolutionOperand& output,
                                                       const Stream& stream,
                                                       StageScratch workspace)
    : compiled_convolution_backward(std::move(compiled)),
      built_convolution(std::move(built)),
      input(input),
      grad_output(grad_output),
      output(output),
      stream(stream),
      workspace(std::move(workspace)) {
    requireCudnnContractOperand(input, "Convolution backward", "input");
    requireCudnnContractOperand(grad_output, "Convolution backward", "grad_output");
    requireCudnnContractOperand(output, "Convolution backward", "output");
}

CudnnFrontendConvolutionOwnershipDiagnostic StampedConvolutionBackward::ownershipDiagnostic() const {
    return convolutionOwnershipDiagnostic(built_convolution, workspace);
}

void StampedConvolutionBackward::run() { runOn(stream); }

void StampedConvolutionBackward::runOn(Stream& run_stream) const {
    if (!built_convolution) {
        throw std::runtime_error("StampedConvolutionBackward missing built convolution payload.");
    }
    if (run_stream != stream) {
        throw std::runtime_error(
            "StampedConvolutionBackward must execute on the same Stream used for stamping because Thor assigns its "
            "operation-local cuDNN Frontend plan to that stamping execution domain.");
    }
    if (!compiled_convolution_backward) {
        throw std::runtime_error("StampedConvolutionBackward missing compiled convolution payload.");
    }

    if (built_convolution->use_cudnn_frontend) {
        std::unordered_map<int64_t, void*> tensor_pack;
        if (compiled_convolution_backward->op == ExprOp::CONV2D_BACKWARD_DATA ||
            compiled_convolution_backward->op == ExprOp::CONV3D_BACKWARD_DATA) {
            tensor_pack[CUDNN_FRONTEND_CONV_W_UID] = input.address();
            tensor_pack[CUDNN_FRONTEND_CONV_Y_UID] = grad_output.address();
            tensor_pack[CUDNN_FRONTEND_CONV_X_UID] = output.address();
            executeFrontendConvolutionGraph(
                *built_convolution,
                run_stream,
                tensor_pack,
                workspace,
                compiled_convolution_backward->op == ExprOp::CONV3D_BACKWARD_DATA ? "CONV3D backward-data" : "CONV2D backward-data");
            return;
        }
        if (compiled_convolution_backward->op == ExprOp::CONV2D_BACKWARD_FILTER ||
            compiled_convolution_backward->op == ExprOp::CONV3D_BACKWARD_FILTER) {
            tensor_pack[CUDNN_FRONTEND_CONV_X_UID] = input.address();
            tensor_pack[CUDNN_FRONTEND_CONV_Y_UID] = grad_output.address();
            tensor_pack[CUDNN_FRONTEND_CONV_W_UID] = output.address();
            executeFrontendConvolutionGraph(
                *built_convolution,
                run_stream,
                tensor_pack,
                workspace,
                compiled_convolution_backward->op == ExprOp::CONV3D_BACKWARD_FILTER ? "CONV3D backward-filter" : "CONV2D backward-filter");
            return;
        }
        throw std::runtime_error("StampedConvolutionBackward received unsupported cuDNN Frontend convolution backward op.");
    }

    throw std::runtime_error("StampedConvolutionBackward received non-frontend convolution payload unexpectedly.");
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

StampedDenseCopy::StampedDenseCopy(const StridedSpan& source, const Tensor& destination, const Stream& stream)
    : source(source), destination(destination), stream(stream) {
    if (!destination.isInitialized() || !destination.isDenseContiguous() || destination.getDescriptor() != source.getDescriptor() ||
        destination.getPlacement() != source.getPlacement()) {
        throw std::invalid_argument("StampedDenseCopy requires a dense destination of the source span's dtype, shape and placement.");
    }
    plan = planCopyToDense(source, destination);
}

void StampedDenseCopy::runOn(Stream& run_stream) const { launchCopyToDense(plan, source, destination, run_stream); }

StampedSanitizePackedTail::StampedSanitizePackedTail(const Tensor& tensor,
                                                     const Tensor& row_partition_offsets,
                                                     uint64_t ragged_batch_size,
                                                     uint64_t packed_row_capacity,
                                                     const Stream& stream)
    : tensor(tensor),
      row_partition_offsets(row_partition_offsets),
      ragged_batch_size(ragged_batch_size),
      packed_row_capacity(packed_row_capacity),
      elements_per_packed_row(packed_row_capacity == 0 ? 0 : tensor.getTotalNumElements() / packed_row_capacity),
      capacity_buckets(packed_row_capacity == 0 ? std::vector<uint64_t>{}
                                                : makeRaggedMatmulCapacityBuckets(packed_row_capacity)),
      stream(stream) {
    if (packed_row_capacity == 0 || ragged_batch_size == 0) {
        throw std::invalid_argument("SANITIZE_PACKED_TAIL requires non-zero packed-row capacity and ragged batch size.");
    }
    if (tensor.getTotalNumElements() == 0 || tensor.getTotalNumElements() % packed_row_capacity != 0 ||
        elements_per_packed_row == 0 || !tensor.isDenseContiguous()) {
        throw std::runtime_error(
            "SANITIZE_PACKED_TAIL requires dense contiguous storage whose element count is divisible by packed-row capacity.");
    }
    if (tensor.getPlacement() != row_partition_offsets.getPlacement()) {
        throw std::runtime_error("SANITIZE_PACKED_TAIL tensor and row-partition offsets must share placement.");
    }
}

void StampedSanitizePackedTail::runOn(Stream& run_stream) const {
    RowPartitionRuntime row_partition = RowPartitionRuntime::fromHostStateCarrier(
        row_partition_offsets, ragged_batch_size, packed_row_capacity);
    const uint64_t active_rows = row_partition.requireHostActiveValueCount();
    const uint64_t selected_rows =
        active_rows == 0 ? capacity_buckets.front() : chooseRaggedMatmulCapacityBucket(active_rows, capacity_buckets);
    if (selected_rows < active_rows || selected_rows > packed_row_capacity) {
        throw std::runtime_error("SANITIZE_PACKED_TAIL selected an invalid physical row extent.");
    }
    if (active_rows == selected_rows) {
        return;
    }

    const uint64_t active_elements = active_rows * elements_per_packed_row;
    const uint64_t sanitize_elements = (selected_rows - active_rows) * elements_per_packed_row;
    Tensor target = tensor;
    target.memsetElementsAsync(run_stream, 0, active_elements, sanitize_elements);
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

StampedEmbeddingLookup::StampedEmbeddingLookup(std::shared_ptr<CompiledEmbeddingLookup> compiled,
                                               const Tensor& indices,
                                               const Tensor& weights,
                                               const Tensor& output,
                                               const Stream& stream,
                                               std::vector<Tensor> epilogue_inputs)
    : compiled_embedding_lookup(std::move(compiled)),
      indices(indices),
      weights(weights),
      output(output),
      stream(stream),
      epilogue_inputs(std::move(epilogue_inputs)) {
    if (!compiled_embedding_lookup) {
        throw std::runtime_error("StampedEmbeddingLookup constructed with null compiled payload.");
    }
    prepared_forward = prepareEmbeddingForward(
        indices,
        weights,
        output,
        compiled_embedding_lookup->has_padding_index ? std::optional<uint64_t>(compiled_embedding_lookup->padding_index) : std::nullopt,
        compiled_embedding_lookup->epilogue);
}

void StampedEmbeddingLookup::runOn(Stream& run_stream) const {
    if (!prepared_forward) {
        throw std::runtime_error("StampedEmbeddingLookup::runOn called with null prepared forward payload.");
    }
    launchPreparedEmbeddingForward(*prepared_forward, indices, weights, output, run_stream, epilogue_inputs);
}

StampedMatmul::StampedMatmul(std::shared_ptr<CompiledMatmul> compiled,
                             std::unique_ptr<BuiltMatmul> built,
                             const StridedSpan& lhs,
                             const StridedSpan& rhs,
                             const std::optional<Tensor>& addend,
                             const Tensor& output,
                             const Stream& stream,
                             StageScratch workspace,
                             std::optional<RuntimeInputValue> alpha_input,
                             std::optional<RuntimeInputValue> beta_input,
                             std::optional<std::string> alpha_runtime_name,
                             std::optional<std::string> beta_runtime_name,
                             std::optional<Tensor> alpha_device_scratch,
                             std::optional<Tensor> beta_device_scratch,
                             std::optional<Tensor> alpha_host_scratch,
                             std::optional<Tensor> beta_host_scratch,
                             std::optional<Tensor> epilogue_aux,
                             std::optional<Tensor> bgrad_output,
                             std::optional<Tensor> row_partition_offsets,
                             bool packed_tails_prepared_externally,
                             const std::optional<MatmulOperands>& group)
    : compiled_matmul(std::move(compiled)),
      built_matmul(std::move(built)),
      lhs(lhs.getSourceTensor()),
      rhs(rhs.getSourceTensor()),
      addend(addend),
      output(output),
      lhs_operand(group.has_value() ? group->lhs.getStorage() : lhs.getStorage()),
      rhs_operand(group.has_value() ? group->rhs.getStorage() : rhs.getStorage()),
      output_operand(group.has_value() ? group->output.getStorage() : TensorSpan(output)),
      c_operand(addend.has_value() && addend.value().getDimensions().size() != 1 ? TensorSpan(addend.value()) : output_operand),
      epilogue_aux(epilogue_aux),
      bgrad_output(bgrad_output),
      row_partition_offsets(std::move(row_partition_offsets)),
      packed_tails_prepared_externally(packed_tails_prepared_externally),
      stream(stream),
      workspace(std::move(workspace)),
      alpha_input(alpha_input),
      beta_input(beta_input),
      alpha_runtime_name(std::move(alpha_runtime_name)),
      beta_runtime_name(std::move(beta_runtime_name)),
      alpha_device_scratch(alpha_device_scratch),
      beta_device_scratch(beta_device_scratch),
      alpha_host_scratch(alpha_host_scratch),
      beta_host_scratch(beta_host_scratch) {
    if (!compiled_matmul) {
        throw std::runtime_error("StampedMatmul requires non-null compiled payload.");
    }
    if (!built_matmul) {
        throw std::runtime_error("StampedMatmul requires non-null built matmul payload.");
    }
    if (compiled_matmul->backward_epilogue != MatmulBackwardEpilogue::Default && !epilogue_aux.has_value()) {
        throw std::runtime_error("StampedMatmul backward cuBLASLt epilogue requires epilogue_aux.");
    }
    if (compiled_matmul->forward_epilogue_aux && !epilogue_aux.has_value()) {
        throw std::runtime_error("StampedMatmul forward cuBLASLt GELU epilogue requires an auxiliary output tensor.");
    }
    if (compiled_matmul->forward_epilogue_aux && compiled_matmul->backward_epilogue != MatmulBackwardEpilogue::Default) {
        throw std::runtime_error("StampedMatmul cannot use forward and backward epilogue auxiliary contracts in one stage.");
    }
    if (compiled_matmul->bgrad_output_dtype.has_value() && !bgrad_output.has_value()) {
        throw std::runtime_error("StampedMatmul backward cuBLASLt bgrad epilogue requires bgrad_output.");
    }
    if (bgrad_output.has_value() && !compiled_matmul->bgrad_output_dtype.has_value()) {
        throw std::runtime_error("StampedMatmul received bgrad_output but the compiled matmul does not declare a bgrad output.");
    }
    if (compiled_matmul->packed_row_binding != MatmulPackedRowBinding::None) {
        if (!this->row_partition_offsets.has_value() || compiled_matmul->ragged_batch_size == 0) {
            throw std::runtime_error("Packed-row MATMUL requires an explicit row-partition runtime binding.");
        }
    } else if (this->row_partition_offsets.has_value()) {
        throw std::runtime_error("Dense MATMUL unexpectedly received a row-partition runtime binding.");
    }
    if (built_matmul->workspace_bytes != 0) {
        if (this->workspace.empty()) {
            throw std::runtime_error("StampedMatmul requires workspace for the chosen optimal kernel.");
        }
        THOR_THROW_IF_FALSE(this->workspace.bytes() >= built_matmul->workspace_bytes);
    }

    // The operands' own rank, not their source tensors': a strided operand may view a source of any rank (a [3]
    // vector read as a [1, 3] matrix).
    if (compiled_matmul->op == ExprOp::MATMUL &&
        (lhs.getDimensions().size() < 2 || rhs.getDimensions().size() < 2 || output.getDimensions().size() < 2)) {
        throw std::runtime_error("Stamped MATMUL requires rank >= 2 tensors.");
    }

    // A strided operand (or a group) is addressed only through lhs_operand / rhs_operand, which only the plain
    // cuBLASLt launch uses; this->lhs / this->rhs are then its source tensors.
    auto isWholeTensor = [](const StridedSpan& operand) {
        return operand.isWholeTensor();
    };
    if ((group.has_value() || !isWholeTensor(lhs) || !isWholeTensor(rhs)) &&
        (!built_matmul->cublas_kernel.has_value() || built_matmul->bucketed_cublas_gemm.has_value() ||
         built_matmul->epilogue_plan || addend.has_value())) {
        throw std::runtime_error(
            "A grouped MATMUL group or a strided matmul operand needs a plain cuBLASLt MATMUL (no addend, epilogue or "
            "packed rows).");
    }

    // Launches skip every check, so verify once here that the operands are as aligned as the chosen
    // algorithm needs. C is the matrix addend, or the output when there is none (or it is a bias).
    if (built_matmul->cublas_kernel.has_value()) {
        built_matmul->cublas_kernel->requireOperandAlignment(lhs_operand, rhs_operand, c_operand, output_operand);
    }
    if (built_matmul->bucketed_cublas_gemm.has_value()) {
        built_matmul->bucketed_cublas_gemm->requireOperandAlignment(this->lhs, this->rhs, output, output);
    }
    if (built_matmul->epilogue_plan) {
        built_matmul->epilogue_plan->requireOperandAlignment(this->lhs, this->rhs, c_operand.tensor, output);
    }
}

namespace {

struct RuntimeLogicalMatmulGeometry {
    uint64_t m = 0;
    uint64_t k = 0;
    uint64_t n = 0;
};

std::optional<RuntimeLogicalMatmulGeometry> runtimeLogicalMatmulGeometry(
    const CompiledMatmul& compiled_matmul,
    const Tensor& lhs,
    const Tensor& rhs,
    const Tensor& row_partition_offsets,
    uint64_t valid_example_count) noexcept {
    try {
        if (compiled_matmul.packed_row_binding == MatmulPackedRowBinding::None ||
            compiled_matmul.packed_row_capacity == 0 || compiled_matmul.ragged_batch_size == 0) {
            return std::nullopt;
        }

        const std::optional<uint64_t> active_rows = runtimeRaggedActiveValueCount(
            row_partition_offsets,
            compiled_matmul.ragged_batch_size,
            compiled_matmul.packed_row_capacity,
            valid_example_count);
        if (!active_rows.has_value()) {
            return std::nullopt;
        }

        const std::vector<uint64_t> lhs_dims = lhs.getDimensions();
        const std::vector<uint64_t> rhs_dims = rhs.getDimensions();
        if (lhs_dims.size() != 2 || rhs_dims.size() != 2) {
            return std::nullopt;
        }

        uint64_t lhs_rows = lhs_dims[0];
        const uint64_t lhs_cols = lhs_dims[1];
        uint64_t rhs_rows = rhs_dims[0];
        const uint64_t rhs_cols = rhs_dims[1];

        const bool binds_lhs = compiled_matmul.packed_row_binding == MatmulPackedRowBinding::RowsA ||
                               compiled_matmul.packed_row_binding == MatmulPackedRowBinding::RowsAAndRowsB;
        const bool binds_rhs = compiled_matmul.packed_row_binding == MatmulPackedRowBinding::RowsB ||
                               compiled_matmul.packed_row_binding == MatmulPackedRowBinding::RowsAAndRowsB;
        if (binds_lhs) {
            if (lhs_rows != compiled_matmul.packed_row_capacity) {
                return std::nullopt;
            }
            lhs_rows = active_rows.value();
        }
        if (binds_rhs) {
            if (rhs_rows != compiled_matmul.packed_row_capacity) {
                return std::nullopt;
            }
            rhs_rows = active_rows.value();
        }

        RuntimeLogicalMatmulGeometry geometry;
        geometry.m = compiled_matmul.transpose_lhs ? lhs_cols : lhs_rows;
        const uint64_t lhs_k = compiled_matmul.transpose_lhs ? lhs_rows : lhs_cols;
        const uint64_t rhs_k = compiled_matmul.transpose_rhs ? rhs_cols : rhs_rows;
        geometry.n = compiled_matmul.transpose_rhs ? rhs_rows : rhs_cols;
        if (lhs_k != rhs_k) {
            return std::nullopt;
        }
        geometry.k = lhs_k;
        return geometry;
    } catch (...) {
        // Logical-work accounting is best-effort telemetry. Geometry failure
        // must never turn an already-submitted batch into a training failure.
        return std::nullopt;
    }
}

}  // namespace

std::optional<uint64_t> StampedMatmul::runtimeLogicalFlopCount(uint64_t valid_example_count) const noexcept {
    try {
        if (!compiled_matmul || compiled_matmul->packed_row_binding == MatmulPackedRowBinding::None ||
            !row_partition_offsets.has_value()) {
            return std::nullopt;
        }
        const std::optional<RuntimeLogicalMatmulGeometry> geometry = runtimeLogicalMatmulGeometry(
            *compiled_matmul, lhs, rhs, row_partition_offsets.value(), valid_example_count);
        if (!geometry.has_value()) {
            return std::nullopt;
        }

        const uint64_t out_numel = raggedFlopCheckedMul(
            geometry->m, geometry->n, "StampedMatmul::runtimeLogicalFlopCount output");
        const bool alpha_dynamic = compiled_matmul->alpha_input_slot != UINT32_MAX;
        const bool beta_dynamic = compiled_matmul->beta_input_slot != UINT32_MAX;
        const bool has_matmul_term = alpha_dynamic || compiled_matmul->alpha != 0.0;
        const bool has_beta_term =
            compiled_matmul->op == ExprOp::GEMM && (beta_dynamic || compiled_matmul->beta != 0.0);

        uint64_t total = 0;
        if (has_matmul_term) {
            const uint64_t mac_flops = raggedFlopCheckedMul(
                raggedFlopCheckedMul(
                    out_numel, geometry->k, "StampedMatmul::runtimeLogicalFlopCount matmul"),
                2,
                "StampedMatmul::runtimeLogicalFlopCount matmul");
            total = raggedFlopCheckedAdd(total, mac_flops, "StampedMatmul::runtimeLogicalFlopCount total");
            if (alpha_dynamic || compiled_matmul->alpha != 1.0) {
                total = raggedFlopCheckedAdd(total, out_numel, "StampedMatmul::runtimeLogicalFlopCount alpha");
            }
        }
        if (has_beta_term) {
            if (beta_dynamic || compiled_matmul->beta != 1.0) {
                total = raggedFlopCheckedAdd(total, out_numel, "StampedMatmul::runtimeLogicalFlopCount beta");
            }
            if (has_matmul_term) {
                total = raggedFlopCheckedAdd(total, out_numel, "StampedMatmul::runtimeLogicalFlopCount accumulation");
            }
        }
        return total;
    } catch (...) {
        return std::nullopt;
    }
}

std::optional<uint64_t> StampedMatmul::runtimeLogicalByteCount(uint64_t valid_example_count) const noexcept {
    try {
        if (!compiled_matmul || compiled_matmul->packed_row_binding == MatmulPackedRowBinding::None ||
            !row_partition_offsets.has_value()) {
            return std::nullopt;
        }
        const std::optional<RuntimeLogicalMatmulGeometry> geometry = runtimeLogicalMatmulGeometry(
            *compiled_matmul, lhs, rhs, row_partition_offsets.value(), valid_example_count);
        if (!geometry.has_value()) {
            return std::nullopt;
        }

        // A zero-sized output consumes no matrix operands.  This mirrors the
        // active-prefix convention used by the other LWA-4 operators: fixed
        // parameters are not charged when there is no logical operation.
        if (geometry->m == 0 || geometry->n == 0) {
            return 0;
        }

        // Derive every byte term from the exact same logical M/K/N geometry as
        // FLOPs.  Transposition changes which stored axis carries the ragged
        // extent, but not the number of logical elements in A, B, or D.
        const uint64_t lhs_elements = raggedFlopCheckedMul(
            geometry->m, geometry->k, "StampedMatmul::runtimeLogicalByteCount lhs elements");
        const uint64_t rhs_elements = raggedFlopCheckedMul(
            geometry->k, geometry->n, "StampedMatmul::runtimeLogicalByteCount rhs elements");
        const uint64_t output_elements = raggedFlopCheckedMul(
            geometry->m, geometry->n, "StampedMatmul::runtimeLogicalByteCount output elements");

        uint64_t bytes = logicalTensorBytesForActiveElements(
            lhs_elements, lhs, "StampedMatmul::runtimeLogicalByteCount lhs");
        bytes = raggedFlopCheckedAdd(
            bytes,
            logicalTensorBytesForActiveElements(
                rhs_elements, rhs, "StampedMatmul::runtimeLogicalByteCount rhs"),
            "StampedMatmul::runtimeLogicalByteCount rhs");
        bytes = raggedFlopCheckedAdd(
            bytes,
            logicalTensorBytesForActiveElements(
                output_elements, output, "StampedMatmul::runtimeLogicalByteCount output"),
            "StampedMatmul::runtimeLogicalByteCount output");
        return bytes;
    } catch (...) {
        return std::nullopt;
    }
}

StampedMatmulKernelDiagnostic StampedMatmul::kernelDiagnostic() const {
    const MatmulCacheKey& key = built_matmul->key;
    StampedMatmulKernelDiagnostic diagnostic;
    diagnostic.m = key.transpose_a ? key.a_cols : key.a_rows;
    diagnostic.k = key.transpose_a ? key.a_rows : key.a_cols;
    const int32_t rhs_k = key.transpose_b ? key.b_cols : key.b_rows;
    diagnostic.n = key.transpose_b ? key.b_rows : key.b_cols;
    if (diagnostic.k != rhs_k) {
        throw std::runtime_error("StampedMatmul kernel diagnostic found incompatible effective GEMM dimensions.");
    }
    diagnostic.batch_count = key.batch_config.batchCount;
    const uint64_t m = static_cast<uint64_t>(diagnostic.m);
    const uint64_t n = static_cast<uint64_t>(diagnostic.n);
    const uint64_t k = static_cast<uint64_t>(diagnostic.k);
    const uint64_t batch = static_cast<uint64_t>(diagnostic.batch_count);
    if (m != 0 && n > std::numeric_limits<uint64_t>::max() / m) {
        throw std::runtime_error("StampedMatmul kernel diagnostic FLOP count overflow.");
    }
    const uint64_t mn = m * n;
    if (mn != 0 && k > std::numeric_limits<uint64_t>::max() / mn) {
        throw std::runtime_error("StampedMatmul kernel diagnostic FLOP count overflow.");
    }
    const uint64_t mnk = mn * k;
    if (mnk != 0 && batch > std::numeric_limits<uint64_t>::max() / mnk) {
        throw std::runtime_error("StampedMatmul kernel diagnostic FLOP count overflow.");
    }
    const uint64_t fma_count = mnk * batch;
    if (fma_count > std::numeric_limits<uint64_t>::max() / 2) {
        throw std::runtime_error("StampedMatmul kernel diagnostic FLOP count overflow.");
    }
    diagnostic.flop_count = fma_count * 2;
    diagnostic.workspace_bytes = built_matmul->workspace_bytes;
    diagnostic.workspace_state_id = workspace.identity();

    if (built_matmul->cublas_kernel.has_value()) {
        const CublasKernel& kernel = built_matmul->cublas_kernel.value();
        diagnostic.has_measured_kernel = kernel.getMeasuredRunCount() > 0;
        diagnostic.waves_count = kernel.getWavesCount(static_cast<int>(gpuNum()));
        if (diagnostic.has_measured_kernel) {
            diagnostic.picker_runtime_ms = kernel.getAverageRunTimeMilliseconds();
        }
        diagnostic.algorithm_id = kernel.getAlgorithmId();
        diagnostic.execution_state_id = kernel.executionStateId();
    } else if (built_matmul->epilogue_plan) {
        diagnostic.execution_state_id = built_matmul->epilogue_plan->executionStateId();
    }
    return diagnostic;
}

std::optional<PackedRowConsumerDiagnostic> StampedMatmul::packedRowConsumerDiagnostic() const {
    if (!built_matmul->bucketed_cublas_gemm.has_value()) {
        return std::nullopt;
    }
    if (!row_partition_offsets.has_value()) {
        throw std::runtime_error("Packed-row MATMUL diagnostic is missing its row-partition runtime binding.");
    }
    RowPartitionRuntime row_partition = RowPartitionRuntime::fromHostStateCarrier(
        row_partition_offsets.value(), compiled_matmul->ragged_batch_size, compiled_matmul->packed_row_capacity);
    const uint64_t active_rows = row_partition.requireHostActiveValueCount();
    const uint64_t selected_rows = built_matmul->bucketed_cublas_gemm->getSelectedCapacityRows(active_rows);
    if (selected_rows < active_rows || selected_rows > compiled_matmul->packed_row_capacity) {
        throw std::runtime_error("Packed-row MATMUL diagnostic selected an invalid physical row extent.");
    }

    PackedRowConsumerDiagnostic diagnostic;
    diagnostic.kind = PackedRowConsumerKind::Matmul;
    diagnostic.active_rows = active_rows;
    diagnostic.selected_rows = selected_rows;
    diagnostic.full_capacity_rows = compiled_matmul->packed_row_capacity;
    diagnostic.sanitized_rows = selected_rows - active_rows;

    auto account_row_bound_operand = [&](const Tensor& tensor) {
        const std::vector<uint64_t> dims = tensor.getDimensions();
        if (dims.size() != 2 || dims[0] != compiled_matmul->packed_row_capacity || dims[1] == 0) {
            throw std::runtime_error("Packed-row MATMUL diagnostic requires contiguous rank-2 row-bound operands.");
        }
        const uint64_t bytes_per_row = tensor.getDescriptor().getArraySizeInBytes(dims[1]);
        diagnostic.full_tail_bytes += (compiled_matmul->packed_row_capacity - active_rows) * bytes_per_row;
        if (diagnostic.sanitized_rows != 0) {
            ++diagnostic.sanitized_operand_count;
            diagnostic.sanitized_bytes += diagnostic.sanitized_rows * bytes_per_row;
        }
    };

    const bool binds_lhs = compiled_matmul->packed_row_binding == MatmulPackedRowBinding::RowsA ||
                           compiled_matmul->packed_row_binding == MatmulPackedRowBinding::RowsAAndRowsB;
    const bool binds_rhs = compiled_matmul->packed_row_binding == MatmulPackedRowBinding::RowsB ||
                           compiled_matmul->packed_row_binding == MatmulPackedRowBinding::RowsAAndRowsB;
    if (binds_lhs) {
        account_row_bound_operand(lhs);
    }
    if (binds_rhs) {
        account_row_bound_operand(rhs);
    }
    return diagnostic;
}

struct ResolvedMatmulScale {
    float host_value = 1.0f;
    const float* ptr = nullptr;
    bool is_device_pointer = false;
    std::optional<Tensor> device_scratch = std::nullopt;
    std::optional<Tensor> host_scratch = std::nullopt;

    explicit ResolvedMatmulScale(std::optional<Tensor> device_scratch = std::nullopt, std::optional<Tensor> host_scratch = std::nullopt)
        : ptr(&host_value), device_scratch(device_scratch), host_scratch(host_scratch) {}

    void refreshHostPointer() {
        if (!is_device_pointer) {
            ptr = &host_value;
        }
    }

    void setDevicePointer(const float* device_ptr) {
        ptr = device_ptr;
        is_device_pointer = true;
    }

    void copyHostValueToDevice(Stream& run_stream) {
        if (!device_scratch.has_value()) {
            throw std::runtime_error("Missing preallocated GEMM device scalar scratch tensor.");
        }
        if (host_scratch.has_value()) {
            std::memcpy(host_scratch.value().getMemPtr(), &host_value, sizeof(float));
            device_scratch.value().copyFromAsync(host_scratch.value(), run_stream);
        } else {
            CUDA_CHECK(cudaMemcpyAsync(device_scratch.value().getMemPtr(), &host_value, sizeof(float), cudaMemcpyHostToDevice, run_stream));
        }
        ptr = reinterpret_cast<const float*>(device_scratch.value().getMemPtr());
        is_device_pointer = true;
    }

    void scaleTensorDeviceValueIntoScratch(const TensorScalarBinding& binding, Stream& run_stream) {
        if (!device_scratch.has_value()) {
            throw std::runtime_error("Missing preallocated GEMM device scalar scratch tensor.");
        }
        if (binding.sourceDType != DataType::FP32) {
            throw std::runtime_error("Dynamic GEMM tensor-backed alpha/beta currently require FP32 source dtype.");
        }
        const char* device_ptr = static_cast<const char*>(binding.buffer.getMemPtr());
        const float* source_ptr = reinterpret_cast<const float*>(device_ptr + binding.byteOffset);
        launchScaleFp32DeviceScalar(source_ptr, static_cast<float*>(device_scratch.value().getMemPtr()), host_value, run_stream);
        ptr = reinterpret_cast<const float*>(device_scratch.value().getMemPtr());
        is_device_pointer = true;
    }

    void copyTensorValueToScratch(const Tensor& tensor, Stream& run_stream) {
        if (!device_scratch.has_value()) {
            throw std::runtime_error("Missing preallocated GEMM device scalar scratch tensor.");
        }
        device_scratch.value().copyFromAsync(tensor, run_stream);
        ptr = reinterpret_cast<const float*>(device_scratch.value().getMemPtr());
        is_device_pointer = true;
    }

    void scaleTensorValueIntoScratch(const Tensor& tensor, Stream& run_stream) {
        if (!device_scratch.has_value()) {
            throw std::runtime_error("Missing preallocated GEMM device scalar scratch tensor.");
        }
        if (tensor.getDataType() == DataType::FP32) {
            launchScaleFp32DeviceScalar(static_cast<const float*>(tensor.getMemPtr()),
                                        static_cast<float*>(device_scratch.value().getMemPtr()),
                                        host_value,
                                        run_stream);
        } else {
            device_scratch.value().copyFromAsync(tensor, run_stream);
            launchScaleFp32DeviceScalar(static_cast<const float*>(device_scratch.value().getMemPtr()),
                                        static_cast<float*>(device_scratch.value().getMemPtr()),
                                        host_value,
                                        run_stream);
        }
        ptr = reinterpret_cast<const float*>(device_scratch.value().getMemPtr());
        is_device_pointer = true;
    }
};

struct ResolvedMatmulScales {
    ResolvedMatmulScale alpha;
    ResolvedMatmulScale beta;
    CublasScalarPointerMode pointer_mode = CublasScalarPointerMode::Host;
};

static const float* getTensorRuntimeScalarDevicePtr(const TensorScalarBinding& binding) {
    if (binding.sourceDType != DataType::FP32) {
        throw std::runtime_error("Dynamic GEMM tensor-backed alpha/beta currently require FP32 source dtype.");
    }
    const char* device_ptr = static_cast<const char*>(binding.buffer.getMemPtr());
    return reinterpret_cast<const float*>(device_ptr + binding.byteOffset);
}

static bool tensorResolvesToSingleElement(const Tensor& tensor) {
    uint64_t numel = 1;
    for (uint64_t d : tensor.getDimensions()) {
        numel *= d;
    }
    return numel == 1;
}

static ResolvedMatmulScale resolveMatmulRuntimeScale(const std::optional<RuntimeInputValue>& bound_input,
                                                     const std::optional<std::string>& runtime_name,
                                                     double base_scale,
                                                     const std::unordered_map<std::string, float>& runtime_scalars,
                                                     const std::optional<Tensor>& device_scratch,
                                                     const std::optional<Tensor>& host_scratch,
                                                     Stream& run_stream) {
    ResolvedMatmulScale resolved(device_scratch, host_scratch);
    resolved.host_value = static_cast<float>(base_scale);
    resolved.ptr = &resolved.host_value;

    bool used_runtime_override = false;
    if (runtime_name.has_value()) {
        auto it = runtime_scalars.find(*runtime_name);
        if (it != runtime_scalars.end()) {
            resolved.host_value *= it->second;
            used_runtime_override = true;
        }
    }
    if (!bound_input.has_value()) {
        return resolved;
    }

    const RuntimeInputValue& value = bound_input.value();
    if (std::holds_alternative<float>(value)) {
        if (!used_runtime_override) {
            resolved.host_value *= std::get<float>(value);
        }
        return resolved;
    }
    if (std::holds_alternative<Tensor>(value)) {
        const Tensor& tensor = std::get<Tensor>(value);
        if (!tensorResolvesToSingleElement(tensor)) {
            throw std::runtime_error("Dynamic GEMM alpha/beta expression must resolve to a single element.");
        }
        if (tensor.getDataType() == DataType::FP32 && resolved.host_value == 1.0f) {
            resolved.setDevicePointer(static_cast<const float*>(tensor.getMemPtr()));
            return resolved;
        }
        if (resolved.host_value == 1.0f) {
            resolved.copyTensorValueToScratch(tensor, run_stream);
            return resolved;
        }
        resolved.scaleTensorValueIntoScratch(tensor, run_stream);
        return resolved;
    }
    if (std::holds_alternative<TensorScalarBinding>(value)) {
        const TensorScalarBinding& binding = std::get<TensorScalarBinding>(value);
        if (resolved.host_value == 1.0f) {
            resolved.setDevicePointer(getTensorRuntimeScalarDevicePtr(binding));
            return resolved;
        }
        resolved.scaleTensorDeviceValueIntoScratch(binding, run_stream);
        return resolved;
    }
    throw std::runtime_error(
        "Dynamic GEMM scale currently requires fp32 runtime scalar, tensor-backed runtime scalar, or single-element tensor bindings.");
}

static ResolvedMatmulScales resolveMatmulRuntimeScales(const std::optional<RuntimeInputValue>& alpha_input,
                                                       const std::optional<RuntimeInputValue>& beta_input,
                                                       const std::optional<std::string>& alpha_runtime_name,
                                                       const std::optional<std::string>& beta_runtime_name,
                                                       double alpha_base_scale,
                                                       double beta_base_scale,
                                                       const std::unordered_map<std::string, float>& runtime_scalars,
                                                       const std::optional<Tensor>& alpha_device_scratch,
                                                       const std::optional<Tensor>& beta_device_scratch,
                                                       const std::optional<Tensor>& alpha_host_scratch,
                                                       const std::optional<Tensor>& beta_host_scratch,
                                                       Stream& run_stream) {
    ResolvedMatmulScales resolved;
    resolved.alpha = resolveMatmulRuntimeScale(
        alpha_input, alpha_runtime_name, alpha_base_scale, runtime_scalars, alpha_device_scratch, alpha_host_scratch, run_stream);
    resolved.beta = resolveMatmulRuntimeScale(
        beta_input, beta_runtime_name, beta_base_scale, runtime_scalars, beta_device_scratch, beta_host_scratch, run_stream);
    resolved.alpha.refreshHostPointer();
    resolved.beta.refreshHostPointer();

    if (resolved.alpha.is_device_pointer || resolved.beta.is_device_pointer) {
        resolved.pointer_mode = CublasScalarPointerMode::Device;
        if (!resolved.alpha.is_device_pointer) {
            resolved.alpha.copyHostValueToDevice(run_stream);
        }
        if (!resolved.beta.is_device_pointer) {
            resolved.beta.copyHostValueToDevice(run_stream);
        }
    }

    return resolved;
}

static CublasMatrixMultiply::EpilogueFusion toCublasEpilogueFusion(MatmulEpilogue epilogue);
static CublasMatrixMultiply::BackwardEpilogueFusion toCublasBackwardEpilogueFusion(MatmulBackwardEpilogue epilogue);

static bool packedMatmulBindsRowsLhs(MatmulPackedRowBinding binding) {
    return binding == MatmulPackedRowBinding::RowsA || binding == MatmulPackedRowBinding::RowsAAndRowsB;
}

static bool packedMatmulBindsRowsRhs(MatmulPackedRowBinding binding) {
    return binding == MatmulPackedRowBinding::RowsB || binding == MatmulPackedRowBinding::RowsAAndRowsB;
}

// Standalone stamped-operation fallback sanitation for bucketed cuBLASLt MATMUL.
// Expression execution inserts explicit StampedSanitizePackedTail dependencies;
// direct StampedMatmul users retain this local path for API compatibility.
static void sanitizePackedMatmulOverreadRows(Tensor tensor,
                                             uint64_t active_rows,
                                             uint64_t selected_rows,
                                             uint64_t full_capacity_rows,
                                             Stream& stream) {
    if (selected_rows > full_capacity_rows || active_rows > selected_rows) {
        throw std::runtime_error("Packed-row MATMUL selected extent is incompatible with its logical active extent.");
    }
    if (active_rows == selected_rows) {
        return;
    }

    const std::vector<uint64_t> dims = tensor.getDimensions();
    if (dims.size() != 2 || dims[0] != full_capacity_rows || dims[1] == 0) {
        throw std::runtime_error("Packed-row MATMUL row-bound operand must be a contiguous rank-2 full-capacity tensor.");
    }

    const uint64_t row_width = dims[1];
    tensor.memsetElementsAsync(stream, 0, active_rows * row_width, (selected_rows - active_rows) * row_width);
}

void StampedMatmul::run() { runOn(stream); }

void StampedMatmul::runOn(Stream& run_stream) const { runOn(run_stream, {}); }

void StampedMatmul::runOn(Stream& run_stream, const std::unordered_map<std::string, float>& runtime_scalars) const {
    // Read at each launch: the stream's shared scratch, or this stage's private buffer on another stream.
    std::optional<Tensor> workspace = this->workspace.tensorFor(run_stream, "MATMUL");
    if (compiled_matmul->op == ExprOp::MATMUL) {
        if (compiled_matmul->backward_epilogue != MatmulBackwardEpilogue::Default) {
            if (compiled_matmul->epilogue != MatmulEpilogue::Default) {
                throw std::runtime_error("Stamped MATMUL cannot combine forward and backward cuBLASLt epilogues in one stage.");
            }
            if (!epilogue_aux.has_value()) {
                throw std::runtime_error("Stamped MATMUL backward epilogue requires epilogue_aux.");
            }
            if (compiled_matmul->transpose_lhs || compiled_matmul->transpose_rhs) {
                throw std::runtime_error(
                    "cuBLASLt MATMUL backward epilogue fusion currently supports only non-transposed row-major stages.");
            }
            const float alphaOne = 1.0f;
            const float betaZero = 0.0f;
            if (!built_matmul->epilogue_plan) {
                throw std::runtime_error("Stamped MATMUL backward epilogue runtime missing compile-time cuBLASLt plan.");
            }
            built_matmul->epilogue_plan->runGemmWithBackwardEpilogue(
                lhs, rhs, std::nullopt, output, &alphaOne, &betaZero, run_stream, CublasScalarPointerMode::Host, workspace);
            return;
        }

        if (compiled_matmul->epilogue == MatmulEpilogue::Default) {
            if (built_matmul->bucketed_cublas_gemm.has_value()) {
                if (!row_partition_offsets.has_value()) {
                    throw std::runtime_error("Packed-row expression MATMUL is missing its row-partition runtime binding.");
                }
                RowPartitionRuntime row_partition = RowPartitionRuntime::fromHostStateCarrier(
                    row_partition_offsets.value(),
                    compiled_matmul->ragged_batch_size,
                    compiled_matmul->packed_row_capacity);
                const uint64_t active_rows = row_partition.requireHostActiveValueCount();
                // cuBLASLt executes a pre-tuned row bucket rather than an arbitrary logical
                // row count. Expression plans prepare the bucket slack through an explicit
                // SANITIZE_PACKED_TAIL dependency; direct StampedMatmul users fall back to
                // local sanitation below. An all-empty batch selects the smallest cached
                // bucket rather than full capacity.
                const uint64_t selected_rows = built_matmul->bucketed_cublas_gemm->getSelectedCapacityRows(active_rows);
                if (!packed_tails_prepared_externally) {
                    if (packedMatmulBindsRowsLhs(compiled_matmul->packed_row_binding)) {
                        sanitizePackedMatmulOverreadRows(
                            lhs, active_rows, selected_rows, compiled_matmul->packed_row_capacity, run_stream);
                    }
                    if (packedMatmulBindsRowsRhs(compiled_matmul->packed_row_binding)) {
                        sanitizePackedMatmulOverreadRows(
                            rhs, active_rows, selected_rows, compiled_matmul->packed_row_capacity, run_stream);
                    }
                }
                const float alphaOne = 1.0f;
                const float betaZero = 0.0f;
                CHECK_CUBLAS(built_matmul->bucketed_cublas_gemm->launchUncheckedPrevalidated(active_rows,
                                                                                              lhs,
                                                                                              rhs,
                                                                                              output,
                                                                                              output,
                                                                                              workspace,
                                                                                              &alphaOne,
                                                                                              &betaZero,
                                                                                              run_stream,
                                                                                              CublasScalarPointerMode::Host));
                // The selected bucket's output slack and all rows beyond it are outside
                // the logical ragged tensor. Do not canonicalize either region after the
                // consumer finishes; a later over-reading consumer must depend on tail
                // preparation for its own selected over-read before use.
                return;
            }
            if (!built_matmul->cublas_kernel.has_value()) {
                throw std::runtime_error("Stamped MATMUL runtime missing compile-time cuBLAS kernel artifact.");
            }
            const float alphaOne = 1.0f;
            const float betaZero = 0.0f;
            CHECK_CUBLAS(built_matmul->cublas_kernel->launchUncheckedPrevalidated(lhs_operand,
                                                                        rhs_operand,
                                                                        output_operand,
                                                                        output_operand,
                                                                        workspace,
                                                                        &alphaOne,
                                                                        &betaZero,
                                                                        run_stream,
                                                                        CublasScalarPointerMode::Host));
            return;
        }

        if (compiled_matmul->transpose_lhs || compiled_matmul->transpose_rhs) {
            throw std::runtime_error("cuBLASLt MATMUL activation epilogue fusion currently supports only non-transposed row-major stages.");
        }
        const float alphaOne = 1.0f;
        const float betaZero = 0.0f;
        if (!built_matmul->epilogue_plan) {
            throw std::runtime_error("Stamped MATMUL epilogue runtime missing compile-time cuBLASLt plan.");
        }
        built_matmul->epilogue_plan->runGemmWithEpilogue(lhs,
                                                         rhs,
                                                         std::nullopt,
                                                         output,
                                                         &alphaOne,
                                                         &betaZero,
                                                         run_stream,
                                                         CublasScalarPointerMode::Host,
                                                         workspace,
                                                         false,
                                                         compiled_matmul->forward_epilogue_aux ? epilogue_aux : std::nullopt);
        return;
    }

    if (lhs.getDimensions().size() != 2 || rhs.getDimensions().size() != 2 || output.getDimensions().size() != 2) {
        throw std::runtime_error("Stamped GEMM currently requires rank-2 matrix tensors.");
    }
    if (!addend.has_value()) {
        throw std::runtime_error("Stamped GEMM requires an addend tensor.");
    }
    const bool use_bias_epilogue = addend.value().getDimensions().size() == 1;
    if (!use_bias_epilogue && addend.value().getDimensions().size() != 2) {
        throw std::runtime_error("Stamped GEMM currently supports rank-2 addend tensors or rank-1 bias epilogue vectors.");
    }

    ResolvedMatmulScales resolved_scales = resolveMatmulRuntimeScales(alpha_input,
                                                                      beta_input,
                                                                      alpha_runtime_name,
                                                                      beta_runtime_name,
                                                                      compiled_matmul->alpha,
                                                                      compiled_matmul->beta,
                                                                      runtime_scalars,
                                                                      alpha_device_scratch,
                                                                      beta_device_scratch,
                                                                      alpha_host_scratch,
                                                                      beta_host_scratch,
                                                                      run_stream);

    const bool use_backward_epilogue = compiled_matmul->backward_epilogue != MatmulBackwardEpilogue::Default;
    if (use_backward_epilogue) {
        if (compiled_matmul->epilogue != MatmulEpilogue::Default) {
            throw std::runtime_error("Stamped GEMM cannot combine forward and backward cuBLASLt epilogues in one stage.");
        }
        if (use_bias_epilogue) {
            throw std::runtime_error(
                "Stamped GEMM backward epilogue requires a rank-2 addend or no addend; rank-1 bias addends are forward epilogues.");
        }
        if (compiled_matmul->transpose_aux) {
            throw std::runtime_error("GEMM cuBLASLt backward epilogue fusion does not support transpose_aux.");
        }
        if (compiled_matmul->transpose_lhs || compiled_matmul->transpose_rhs) {
            throw std::runtime_error("GEMM cuBLASLt backward epilogue fusion currently supports only non-transposed row-major stages.");
        }
        if (!built_matmul->epilogue_plan) {
            throw std::runtime_error("Stamped GEMM backward epilogue runtime missing compile-time cuBLASLt plan.");
        }
        built_matmul->epilogue_plan->runGemmWithBackwardEpilogue(lhs,
                                                                 rhs,
                                                                 addend,
                                                                 output,
                                                                 resolved_scales.alpha.ptr,
                                                                 resolved_scales.beta.ptr,
                                                                 run_stream,
                                                                 resolved_scales.pointer_mode,
                                                                 workspace);
        return;
    }

    const bool use_cublaslt_epilogue_wrapper =
        use_bias_epilogue || compiled_matmul->epilogue != MatmulEpilogue::Default || use_backward_epilogue;
    if (use_cublaslt_epilogue_wrapper) {
        if (compiled_matmul->transpose_aux) {
            throw std::runtime_error("GEMM cuBLASLt epilogue fusion does not support transpose_aux.");
        }
        if (compiled_matmul->transpose_lhs || compiled_matmul->transpose_rhs) {
            throw std::runtime_error("GEMM cuBLASLt epilogue fusion currently supports only non-transposed row-major stages.");
        }
        if (use_bias_epilogue) {
            if (addend.value().getDescriptor().getDataType() != output.getDescriptor().getDataType()) {
                throw std::runtime_error("GEMM bias epilogue requires the bias dtype to match the output dtype.");
            }
            if (resolved_scales.beta.is_device_pointer || resolved_scales.beta.host_value != 1.0f) {
                throw std::runtime_error("GEMM bias epilogue currently requires an unscaled +bias addend.");
            }
        }
        if (!built_matmul->epilogue_plan) {
            throw std::runtime_error("Stamped GEMM epilogue runtime missing compile-time cuBLASLt plan.");
        }
        built_matmul->epilogue_plan->runGemmWithEpilogue(lhs,
                                                         rhs,
                                                         addend.value(),
                                                         output,
                                                         resolved_scales.alpha.ptr,
                                                         resolved_scales.beta.ptr,
                                                         run_stream,
                                                         resolved_scales.pointer_mode,
                                                         workspace,
                                                         use_bias_epilogue,
                                                         compiled_matmul->forward_epilogue_aux ? epilogue_aux : std::nullopt);
        return;
    }

    if (!built_matmul->cublas_kernel.has_value()) {
        throw std::runtime_error("Stamped GEMM runtime missing compile-time cuBLAS kernel artifact.");
    }
    CHECK_CUBLAS(built_matmul->cublas_kernel->launchUncheckedPrevalidated(lhs_operand,
                                                                rhs_operand,
                                                                c_operand,
                                                                output_operand,
                                                                workspace,
                                                                resolved_scales.alpha.ptr,
                                                                resolved_scales.beta.ptr,
                                                                run_stream,
                                                                resolved_scales.pointer_mode));
}

void StampedMatmul::runOnConditionalGraphCapture(Stream& run_stream) const {
    if (!alpha_runtime_name.has_value() && !beta_runtime_name.has_value()) {
        runOn(run_stream);
        return;
    }
    std::optional<Tensor> workspace = this->workspace.tensorFor(run_stream, "MATMUL");
    if (compiled_matmul->op != ExprOp::GEMM) {
        throw std::runtime_error("Conditional graph host runtime scalar capture is only expected for GEMM scale inputs.");
    }
    if (lhs.getDimensions().size() != 2 || rhs.getDimensions().size() != 2 || output.getDimensions().size() != 2) {
        throw std::runtime_error("Stamped GEMM currently requires rank-2 matrix tensors.");
    }
    if (!addend.has_value()) {
        throw std::runtime_error("Stamped GEMM requires an addend tensor.");
    }

    auto resolve_scale = [&](const std::optional<RuntimeInputValue>& bound_input,
                             const std::optional<std::string>& runtime_name,
                             double base_scale,
                             const std::optional<Tensor>& device_scratch,
                             const std::optional<Tensor>& host_scratch) {
        if (runtime_name.has_value()) {
            if (!device_scratch.has_value()) {
                throw std::runtime_error("Conditional graph dynamic GEMM scale is missing device scalar scratch.");
            }
            ResolvedMatmulScale resolved(device_scratch, host_scratch);
            resolved.host_value = static_cast<float>(base_scale);
            resolved.setDevicePointer(static_cast<const float*>(device_scratch->getMemPtr()));
            return resolved;
        }
        return resolveMatmulRuntimeScale(
            bound_input, runtime_name, base_scale, {}, device_scratch, host_scratch, run_stream);
    };

    ResolvedMatmulScales resolved_scales;
    resolved_scales.alpha = resolve_scale(alpha_input,
                                          alpha_runtime_name,
                                          compiled_matmul->alpha,
                                          alpha_device_scratch,
                                          alpha_host_scratch);
    resolved_scales.beta = resolve_scale(beta_input,
                                         beta_runtime_name,
                                         compiled_matmul->beta,
                                         beta_device_scratch,
                                         beta_host_scratch);
    resolved_scales.alpha.refreshHostPointer();
    resolved_scales.beta.refreshHostPointer();
    if (resolved_scales.alpha.is_device_pointer || resolved_scales.beta.is_device_pointer) {
        resolved_scales.pointer_mode = CublasScalarPointerMode::Device;
        if (!resolved_scales.alpha.is_device_pointer) {
            resolved_scales.alpha.copyHostValueToDevice(run_stream);
        }
        if (!resolved_scales.beta.is_device_pointer) {
            resolved_scales.beta.copyHostValueToDevice(run_stream);
        }
    }

    const bool use_bias_epilogue = addend.value().getDimensions().size() == 1;
    if (!use_bias_epilogue && addend.value().getDimensions().size() != 2) {
        throw std::runtime_error("Stamped GEMM currently supports rank-2 addend tensors or rank-1 bias epilogue vectors.");
    }
    const bool use_backward_epilogue = compiled_matmul->backward_epilogue != MatmulBackwardEpilogue::Default;
    if (use_backward_epilogue) {
        if (compiled_matmul->epilogue != MatmulEpilogue::Default) {
            throw std::runtime_error("Stamped GEMM cannot combine forward and backward cuBLASLt epilogues in one stage.");
        }
        if (use_bias_epilogue) {
            throw std::runtime_error(
                "Stamped GEMM backward epilogue requires a rank-2 addend or no addend; rank-1 bias addends are forward epilogues.");
        }
        if (compiled_matmul->transpose_aux) {
            throw std::runtime_error("GEMM cuBLASLt backward epilogue fusion does not support transpose_aux.");
        }
        if (compiled_matmul->transpose_lhs || compiled_matmul->transpose_rhs) {
            throw std::runtime_error("GEMM cuBLASLt backward epilogue fusion currently supports only non-transposed row-major stages.");
        }
        if (!built_matmul->epilogue_plan) {
            throw std::runtime_error("Stamped GEMM backward epilogue runtime missing compile-time cuBLASLt plan.");
        }
        built_matmul->epilogue_plan->runGemmWithBackwardEpilogue(lhs,
                                                                 rhs,
                                                                 addend,
                                                                 output,
                                                                 resolved_scales.alpha.ptr,
                                                                 resolved_scales.beta.ptr,
                                                                 run_stream,
                                                                 resolved_scales.pointer_mode,
                                                                 workspace);
        return;
    }

    const bool use_cublaslt_epilogue_wrapper =
        use_bias_epilogue || compiled_matmul->epilogue != MatmulEpilogue::Default || use_backward_epilogue;
    if (use_cublaslt_epilogue_wrapper) {
        if (compiled_matmul->transpose_aux) {
            throw std::runtime_error("GEMM cuBLASLt epilogue fusion does not support transpose_aux.");
        }
        if (compiled_matmul->transpose_lhs || compiled_matmul->transpose_rhs) {
            throw std::runtime_error("GEMM cuBLASLt epilogue fusion currently supports only non-transposed row-major stages.");
        }
        if (use_bias_epilogue) {
            if (addend.value().getDescriptor().getDataType() != output.getDescriptor().getDataType()) {
                throw std::runtime_error("GEMM bias epilogue requires the bias dtype to match the output dtype.");
            }
            if (beta_runtime_name.has_value() || resolved_scales.beta.host_value != 1.0f) {
                throw std::runtime_error("GEMM bias epilogue currently requires an unscaled +bias addend.");
            }
        }
        if (!built_matmul->epilogue_plan) {
            throw std::runtime_error("Stamped GEMM epilogue runtime missing compile-time cuBLASLt plan.");
        }
        built_matmul->epilogue_plan->runGemmWithEpilogue(lhs,
                                                         rhs,
                                                         addend.value(),
                                                         output,
                                                         resolved_scales.alpha.ptr,
                                                         resolved_scales.beta.ptr,
                                                         run_stream,
                                                         resolved_scales.pointer_mode,
                                                         workspace,
                                                         use_bias_epilogue,
                                                         compiled_matmul->forward_epilogue_aux ? epilogue_aux : std::nullopt);
        return;
    }

    if (!built_matmul->cublas_kernel.has_value()) {
        throw std::runtime_error("Stamped GEMM runtime missing compile-time cuBLAS kernel artifact.");
    }
    CHECK_CUBLAS(built_matmul->cublas_kernel->launchUncheckedPrevalidated(lhs_operand,
                                                                          rhs_operand,
                                                                          c_operand,
                                                                          output_operand,
                                                                          workspace,
                                                                          resolved_scales.alpha.ptr,
                                                                          resolved_scales.beta.ptr,
                                                                          run_stream,
                                                                          resolved_scales.pointer_mode));
}

StampedScanMinMaxBackward::StampedScanMinMaxBackward(std::shared_ptr<CompiledScanMinMaxBackward> compiled,
                                                     const Tensor& input,
                                                     const Tensor& grad_output,
                                                     const Tensor& output,
                                                     const Stream& stream,
                                                     std::optional<Tensor> segment_offsets)
    : compiled_scan_minmax_backward(std::move(compiled)),
      input(input),
      grad_output(grad_output),
      output(output),
      segment_offsets(std::move(segment_offsets)),
      stream(stream) {
    if (!compiled_scan_minmax_backward) {
        throw std::runtime_error("StampedScanMinMaxBackward requires a compiled descriptor.");
    }
    if (input.getDataType() != compiled_scan_minmax_backward->input_dtype ||
        grad_output.getDataType() != compiled_scan_minmax_backward->grad_output_dtype ||
        output.getDataType() != compiled_scan_minmax_backward->output_dtype) {
        throw std::runtime_error("StampedScanMinMaxBackward tensor dtypes do not match the compiled descriptor.");
    }
    if (grad_output.getDimensions() != input.getDimensions() || output.getDimensions() != input.getDimensions()) {
        throw std::runtime_error("StampedScanMinMaxBackward expects input, grad and output with matching shapes.");
    }
    if (compiled_scan_minmax_backward->segmented_by_offsets != this->segment_offsets.has_value()) {
        throw std::runtime_error("StampedScanMinMaxBackward segmented-offset input does not match the compiled descriptor.");
    }
    const std::vector<uint64_t> dims = input.getDimensions();
    checkedFinalScanAxis(dims, compiled_scan_minmax_backward->axis);

    // Thor's fused kernel; its constructor refuses what it does not take (ScanMinMaxBackward.h).
    const bool min = compiled_scan_minmax_backward->value_op == ScanOp::Min;
    const SegmentedScanMode mode = segmentedScanModeFor(compiled_scan_minmax_backward->mode);
    const SegmentedScanDirection direction = segmentedScanDirectionFor(compiled_scan_minmax_backward->reverse);
    if (this->segment_offsets.has_value()) {
        backward = std::make_shared<const ScanMinMaxBackward>(min, mode, direction, input, grad_output, output, this->segment_offsets.value());
    } else {
        const uint64_t row_length = dims.empty() ? input.getTotalNumElements() : dims.back();
        backward = std::make_shared<const ScanMinMaxBackward>(min, mode, direction, input, grad_output, output, row_length);
    }
}

std::optional<uint64_t> StampedScanMinMaxBackward::runtimeLogicalElementCount(uint64_t valid_example_count) const noexcept {
    try {
        if (!compiled_scan_minmax_backward || !compiled_scan_minmax_backward->segmented_by_offsets ||
            !segment_offsets.has_value()) {
            return std::nullopt;
        }
        const std::vector<uint64_t> offset_dims = segment_offsets->getDimensions();
        if (offset_dims.size() != 1 || offset_dims[0] < 2) {
            return std::nullopt;
        }
        const uint64_t batch_size = offset_dims[0] - 1;
        return runtimeRaggedActiveValueCount(
            segment_offsets.value(), batch_size, input.getTotalNumElements(), valid_example_count);
    } catch (...) {
        return std::nullopt;
    }
}

std::optional<uint64_t> StampedScanMinMaxBackward::runtimeLogicalFlopCount(uint64_t valid_example_count) const {
    const std::optional<uint64_t> active_elements = runtimeLogicalElementCount(valid_example_count);
    if (!active_elements.has_value()) {
        return std::nullopt;
    }
    return raggedFlopCheckedMul(active_elements.value(), 4, "StampedScanMinMaxBackward");
}

std::optional<uint64_t> StampedScanMinMaxBackward::runtimeLogicalByteCount(uint64_t valid_example_count) const noexcept {
    try {
        const std::optional<uint64_t> active_elements = runtimeLogicalElementCount(valid_example_count);
        if (!active_elements.has_value()) {
            return std::nullopt;
        }
        if (active_elements.value() == 0) {
            return 0;
        }
        uint64_t bytes = logicalTensorBytesForActiveElements(
            active_elements.value(), input, "StampedScanMinMaxBackward::runtimeLogicalByteCount input");
        bytes = raggedFlopCheckedAdd(
            bytes,
            logicalTensorBytesForActiveElements(
                active_elements.value(), grad_output, "StampedScanMinMaxBackward::runtimeLogicalByteCount grad"),
            "StampedScanMinMaxBackward::runtimeLogicalByteCount grad");
        bytes = raggedFlopCheckedAdd(
            bytes,
            logicalTensorBytesForActiveElements(
                active_elements.value(), output, "StampedScanMinMaxBackward::runtimeLogicalByteCount output"),
            "StampedScanMinMaxBackward::runtimeLogicalByteCount output");
        return bytes;
    } catch (...) {
        return std::nullopt;
    }
}

void StampedScanMinMaxBackward::run() { runOn(stream); }

void StampedScanMinMaxBackward::runOn(Stream& run_stream) { backward->runOn(run_stream); }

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

void StampedReduceMinMaxBackward::runOn(Stream& run_stream) {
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

static uint64_t conditionalPredicateNumel(const Tensor& predicate) {
    uint64_t numel = 1;
    for (uint64_t d : predicate.getDimensions()) {
        numel *= d;
    }
    return numel;
}

static void validateConditionalPredicateTensor(const Tensor& predicate) {
    if (!predicate.isInitialized()) {
        throw std::runtime_error("Graph-level conditional predicate output tensor is not initialized.");
    }
    if (predicate.getPlacement().getMemDevice() != TensorPlacement::MemDevices::GPU) {
        throw std::runtime_error("Graph-level conditional predicate output must live on GPU.");
    }
    if (predicate.getDataType() != DataType::BOOLEAN) {
        throw std::runtime_error("Graph-level conditional predicate output must have BOOLEAN dtype.");
    }
    if (conditionalPredicateNumel(predicate) != 1) {
        throw std::runtime_error("Graph-level conditional predicate output must contain exactly one element.");
    }
}

static std::vector<cudaGraphNode_t> graphNodes(cudaGraph_t graph) {
    size_t node_count = 0;
    CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &node_count));

    std::vector<cudaGraphNode_t> nodes(node_count);
    if (node_count != 0) {
        CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &node_count));
        nodes.resize(node_count);
    }
    return nodes;
}

static std::vector<cudaGraphNode_t> graphLeafNodes(cudaGraph_t graph) {
    std::vector<cudaGraphNode_t> nodes = graphNodes(graph);
    std::vector<cudaGraphNode_t> leaves;
    leaves.reserve(nodes.size());
    for (cudaGraphNode_t node : nodes) {
        size_t dependent_count = 0;
        CUDA_CHECK(cudaGraphNodeGetDependentNodes(node, nullptr, nullptr, &dependent_count));
        if (dependent_count == 0) {
            leaves.push_back(node);
        }
    }
    return leaves;
}

namespace detail {
struct ConditionalGraphCaptureAccess {
    static const std::vector<StampedExecutionStage>& steps(const StampedExecutionPlan& plan) { return plan.steps; }

    static Stream stampedStream(const StampedExecutionPlan& plan) { return plan.stream; }

    static bool hasOutputMaterializations(const StampedExecutionPlan& plan) { return !plan.output_materializations.empty(); }

    static void materializeOutputs(const StampedExecutionPlan& plan, Stream& capture_stream) {
        plan.materializeOutputsOn(capture_stream);
    }

    static const StampedExecutionPlan& predicatePlan(const StampedConditional& conditional) {
        return *conditional.predicate_plan;
    }

    static const StampedExecutionPlan& thenPlan(const StampedConditional& conditional) { return *conditional.then_plan; }

    static const StampedExecutionPlan& elsePlan(const StampedConditional& conditional) { return *conditional.else_plan; }

    static std::vector<ConditionalRuntimeScalarKernelArgument> fusedRuntimeScalarArguments(const StampedEquation& equation) {
        std::vector<ConditionalRuntimeScalarKernelArgument> arguments;
        THOR_THROW_IF_FALSE(equation.compiledEquation != nullptr);
        for (uint32_t i = 0; i < equation.compiledEquation->input_kinds.size(); ++i) {
            if (equation.compiledEquation->input_kinds[i] == NamedInput::Kind::RuntimeScalarFp32) {
                arguments.push_back(ConditionalRuntimeScalarKernelArgument{
                    .kernel_argument_index = i,
                    .name = equation.inputNames.at(i),
                    .multiplier = 1.0f,
                });
            }
        }
        return arguments;
    }

    static uint32_t fusedKernelArgumentCount(const StampedEquation& equation) {
        THOR_THROW_IF_FALSE(equation.compiledEquation != nullptr);
        uint32_t count = static_cast<uint32_t>(equation.compiledEquation->numInputs() + equation.outputs.size());
        count += equation.compiledEquation->launch_kind == CompiledEquation::LaunchKind::FusedTiledTranspose ? 3U : 1U;
        return count;
    }

    static std::vector<ConditionalRuntimeScalarKernelArgument> cudaRuntimeScalarArguments(const StampedCudaKernel& kernel) {
        std::vector<ConditionalRuntimeScalarKernelArgument> arguments;
        for (uint32_t i = 0; i < kernel.params.size(); ++i) {
            if (kernel.params[i].kind == StampedCudaKernelParam::Kind::HostRuntimeScalar) {
                arguments.push_back(ConditionalRuntimeScalarKernelArgument{
                    .kernel_argument_index = i,
                    .name = kernel.params[i].name,
                    .multiplier = 1.0f,
                });
            }
        }
        return arguments;
    }

    static uint32_t cudaKernelArgumentCount(const StampedCudaKernel& kernel) {
        return static_cast<uint32_t>(kernel.params.size());
    }

    static std::optional<std::tuple<std::string, float, float*>> matmulAlphaHostRuntimeScalar(StampedMatmul& matmul) {
        if (!matmul.alpha_runtime_name.has_value()) {
            return std::nullopt;
        }
        if (!matmul.alpha_device_scratch.has_value()) {
            throw std::runtime_error("Conditional graph dynamic GEMM alpha is missing device scalar scratch.");
        }
        return std::make_tuple(*matmul.alpha_runtime_name,
                               static_cast<float>(matmul.compiled_matmul->alpha),
                               const_cast<float*>(matmul.alpha_device_scratch->getMemPtr<float>()));
    }

    static std::optional<std::tuple<std::string, float, float*>> matmulBetaHostRuntimeScalar(StampedMatmul& matmul) {
        if (!matmul.beta_runtime_name.has_value()) {
            return std::nullopt;
        }
        if (!matmul.beta_device_scratch.has_value()) {
            throw std::runtime_error("Conditional graph dynamic GEMM beta is missing device scalar scratch.");
        }
        return std::make_tuple(*matmul.beta_runtime_name,
                               static_cast<float>(matmul.compiled_matmul->beta),
                               const_cast<float*>(matmul.beta_device_scratch->getMemPtr<float>()));
    }

    static void runMatmulForConditionalGraphCapture(const StampedMatmul& matmul, Stream& stream) {
        matmul.runOnConditionalGraphCapture(stream);
    }
};
}  // namespace detail

template <typename CaptureFn>
static void captureIntoExistingGraph(cudaGraph_t graph,
                                     Stream& capture_stream,
                                     const std::vector<cudaGraphNode_t>& dependencies,
                                     CaptureFn&& capture_fn) {
    cudaGraph_t captured_graph = nullptr;
    const cudaGraphNode_t* deps = dependencies.empty() ? nullptr : dependencies.data();
    CUDA_CHECK(
        cudaStreamBeginCaptureToGraph(capture_stream.getStream(), graph, deps, nullptr, dependencies.size(), cudaStreamCaptureModeGlobal));

    try {
        capture_fn();
        CUDA_CHECK(cudaStreamEndCapture(capture_stream.getStream(), &captured_graph));
    } catch (...) {
        cudaGraph_t aborted_graph = nullptr;
        cudaError_t end_status = cudaStreamEndCapture(capture_stream.getStream(), &aborted_graph);
        if (end_status == cudaSuccess && aborted_graph != nullptr && aborted_graph != graph) {
            (void)cudaGraphDestroy(aborted_graph);
        } else if (end_status != cudaSuccess) {
            (void)cudaGetLastError();
        }
        throw;
    }

    if (captured_graph != graph) {
        throw std::runtime_error("CUDA graph capture did not return the requested target graph.");
    }
}

static cudaGraphNode_t uniqueNewKernelNode(cudaGraph_t graph, const std::vector<cudaGraphNode_t>& before_nodes) {
    std::unordered_set<cudaGraphNode_t> before(before_nodes.begin(), before_nodes.end());
    cudaGraphNode_t kernel_node = nullptr;
    for (cudaGraphNode_t node : graphNodes(graph)) {
        if (before.contains(node)) {
            continue;
        }
        cudaGraphNodeType type{};
        CUDA_CHECK(cudaGraphNodeGetType(node, &type));
        if (type != cudaGraphNodeTypeKernel) {
            continue;
        }
        if (kernel_node != nullptr) {
            throw std::runtime_error("Conditional runtime scalar capture produced multiple kernel nodes for one scalar-bound stage.");
        }
        kernel_node = node;
    }
    if (kernel_node == nullptr) {
        throw std::runtime_error("Conditional runtime scalar capture did not produce a CUDA kernel node.");
    }
    return kernel_node;
}

static void registerConditionalRuntimeScalarKernelBinding(
    cudaGraphNode_t kernel_node,
    uint32_t kernel_argument_count,
    std::vector<detail::ConditionalRuntimeScalarKernelArgument> runtime_arguments,
    bool use_driver_api,
    std::vector<detail::ConditionalRuntimeScalarKernelBinding>& bindings) {
    if (runtime_arguments.empty()) {
        return;
    }

    detail::ConditionalRuntimeScalarKernelBinding binding;
    binding.source_node = kernel_node;
    binding.use_driver_api = use_driver_api;
    if (use_driver_api) {
        CUDA_KERNEL_NODE_PARAMS params{};
        CU_CHECK(graphKernelNodeGetParams(reinterpret_cast<CUgraphNode>(kernel_node), &params));
        if (params.kernelParams == nullptr || params.extra != nullptr) {
            throw std::runtime_error(
                "Conditional host runtime scalar updates require CUDA driver kernel nodes captured with kernelParams arguments.");
        }
        binding.driver_template_params = params;
        binding.template_kernel_params.assign(params.kernelParams, params.kernelParams + kernel_argument_count);
    } else {
        cudaKernelNodeParams params{};
        CUDA_CHECK(cudaGraphKernelNodeGetParams(kernel_node, &params));
        if (params.kernelParams == nullptr || params.extra != nullptr) {
            throw std::runtime_error(
                "Conditional host runtime scalar updates require CUDA runtime kernel nodes captured with kernelParams arguments.");
        }
        binding.runtime_template_params = params;
        binding.template_kernel_params.assign(params.kernelParams, params.kernelParams + kernel_argument_count);
    }
    binding.launch_kernel_params = binding.template_kernel_params;
    binding.runtime_arguments = std::move(runtime_arguments);
    binding.runtime_values.resize(binding.runtime_arguments.size());
    for (const auto& argument : binding.runtime_arguments) {
        if (argument.kernel_argument_index >= binding.template_kernel_params.size()) {
            throw std::runtime_error("Conditional runtime scalar kernel argument index is out of range.");
        }
    }
    bindings.push_back(std::move(binding));
}

static std::unordered_set<std::string> runtimeScalarNamesForStage(const StampedExecutionStage& stage);

static std::unordered_map<std::string, float> placeholderRuntimeScalarsForStage(const StampedExecutionStage& stage) {
    std::unordered_map<std::string, float> placeholders;
    std::unordered_set<std::string> names = runtimeScalarNamesForStage(stage);
    placeholders.reserve(names.size());
    for (const std::string& name : names) {
        placeholders.emplace(name, 1.0f);
    }
    return placeholders;
}

static cudaGraphNode_t appendConditionalPlansIntoGraph(
    const StampedExecutionPlan& predicate_plan,
    const StampedExecutionPlan& then_plan,
    const StampedExecutionPlan& else_plan,
    cudaGraph_t graph,
    Stream& capture_stream,
    const std::vector<cudaGraphNode_t>& dependencies,
    std::vector<detail::ConditionalRuntimeScalarKernelBinding>& runtime_scalar_bindings);

static std::vector<cudaGraphNode_t> appendPlanSequentiallyIntoGraph(
    const StampedExecutionPlan& plan,
    cudaGraph_t graph,
    Stream& capture_stream,
    std::vector<detail::ConditionalRuntimeScalarKernelBinding>& runtime_scalar_bindings,
    const std::vector<cudaGraphNode_t>& dependencies = {}) {
    std::vector<cudaGraphNode_t> current_dependencies = dependencies;
    for (const StampedExecutionStage& stage : detail::ConditionalGraphCaptureAccess::steps(plan)) {
        if (stage.kind == StampedExecutionStage::Kind::Conditional) {
            THOR_THROW_IF_FALSE(stage.conditional != nullptr);
            const StampedConditional& conditional = *stage.conditional;
            cudaGraphNode_t conditional_node = appendConditionalPlansIntoGraph(
                detail::ConditionalGraphCaptureAccess::predicatePlan(conditional),
                detail::ConditionalGraphCaptureAccess::thenPlan(conditional),
                detail::ConditionalGraphCaptureAccess::elsePlan(conditional),
                graph,
                capture_stream,
                current_dependencies,
                runtime_scalar_bindings);
            current_dependencies = {conditional_node};
            continue;
        }

        // Allocates, so it must happen before capture begins.
        stage.privatizeScratchForGraphCapture();

        const std::unordered_set<std::string> stage_runtime_scalar_names = runtimeScalarNamesForStage(stage);
        if (stage_runtime_scalar_names.empty()) {
            if (stage.requiresStampedStream()) {
                // Thor gives convolution stages stamping-stream affinity so their
                // operation-local plan/workspace state remains in one execution domain,
                // even while capturing into a conditional CUDA graph. This is Thor's
                // ownership policy, not a cuDNN exact-handle-affinity requirement.
                Stream stamped_stream = detail::ConditionalGraphCaptureAccess::stampedStream(plan);
                captureIntoExistingGraph(graph, stamped_stream, current_dependencies, [&]() { stage.runOn(stamped_stream); });
            } else {
                captureIntoExistingGraph(graph, capture_stream, current_dependencies, [&]() { stage.runOn(capture_stream); });
            }
            current_dependencies = graphLeafNodes(graph);
            continue;
        }

        if (stage.kind == StampedExecutionStage::Kind::FusedKernel) {
            THOR_THROW_IF_FALSE(stage.kernel != nullptr);
            const std::vector<cudaGraphNode_t> before_nodes = graphNodes(graph);
            const std::unordered_map<std::string, float> placeholders = placeholderRuntimeScalarsForStage(stage);
            captureIntoExistingGraph(graph, capture_stream, current_dependencies, [&]() {
                stage.kernel->runOn(capture_stream, placeholders);
            });
            cudaGraphNode_t kernel_node = uniqueNewKernelNode(graph, before_nodes);
            registerConditionalRuntimeScalarKernelBinding(
                kernel_node,
                detail::ConditionalGraphCaptureAccess::fusedKernelArgumentCount(*stage.kernel),
                detail::ConditionalGraphCaptureAccess::fusedRuntimeScalarArguments(*stage.kernel),
                /*use_driver_api=*/true,
                runtime_scalar_bindings);
            current_dependencies = graphLeafNodes(graph);
            continue;
        }

        if (stage.kind == StampedExecutionStage::Kind::PaddedRaggedPointwise) {
            THOR_THROW_IF_FALSE(stage.padded_ragged_pointwise != nullptr);
            const std::vector<cudaGraphNode_t> before_nodes = graphNodes(graph);
            const std::unordered_map<std::string, float> placeholders = placeholderRuntimeScalarsForStage(stage);
            captureIntoExistingGraph(graph, capture_stream, current_dependencies, [&]() {
                stage.padded_ragged_pointwise->runOn(capture_stream, placeholders);
            });
            cudaGraphNode_t kernel_node = uniqueNewKernelNode(graph, before_nodes);
            const StampedEquation& invocation = stage.padded_ragged_pointwise->currentInvocationForCapture();
            registerConditionalRuntimeScalarKernelBinding(
                kernel_node,
                detail::ConditionalGraphCaptureAccess::fusedKernelArgumentCount(invocation),
                detail::ConditionalGraphCaptureAccess::fusedRuntimeScalarArguments(invocation),
                /*use_driver_api=*/true,
                runtime_scalar_bindings);
            current_dependencies = graphLeafNodes(graph);
            continue;
        }

        if (stage.kind == StampedExecutionStage::Kind::CudaKernel) {
            THOR_THROW_IF_FALSE(stage.cuda_kernel != nullptr);
            const std::vector<cudaGraphNode_t> before_nodes = graphNodes(graph);
            const std::unordered_map<std::string, float> placeholders = placeholderRuntimeScalarsForStage(stage);
            captureIntoExistingGraph(graph, capture_stream, current_dependencies, [&]() {
                stage.cuda_kernel->runOn(capture_stream, placeholders);
            });
            cudaGraphNode_t kernel_node = uniqueNewKernelNode(graph, before_nodes);
            registerConditionalRuntimeScalarKernelBinding(
                kernel_node,
                detail::ConditionalGraphCaptureAccess::cudaKernelArgumentCount(*stage.cuda_kernel),
                detail::ConditionalGraphCaptureAccess::cudaRuntimeScalarArguments(*stage.cuda_kernel),
                /*use_driver_api=*/true,
                runtime_scalar_bindings);
            current_dependencies = graphLeafNodes(graph);
            continue;
        }

        if (stage.kind == StampedExecutionStage::Kind::Matmul) {
            THOR_THROW_IF_FALSE(stage.matmul != nullptr);
            StampedMatmul& matmul = *stage.matmul;

            auto capture_runtime_scalar_write = [&](const std::optional<std::tuple<std::string, float, float*>>& spec) {
                if (!spec.has_value()) {
                    return;
                }
                const auto& [name, multiplier, destination] = spec.value();
                const std::vector<cudaGraphNode_t> before_nodes = graphNodes(graph);
                captureIntoExistingGraph(graph, capture_stream, current_dependencies, [&]() {
                    launchWriteFp32DeviceScalar(destination, multiplier, capture_stream.getStream());
                });
                cudaGraphNode_t kernel_node = uniqueNewKernelNode(graph, before_nodes);
                registerConditionalRuntimeScalarKernelBinding(
                    kernel_node,
                    2,
                    {detail::ConditionalRuntimeScalarKernelArgument{
                        .kernel_argument_index = 1,
                        .name = name,
                        .multiplier = multiplier,
                    }},
                    /*use_driver_api=*/false,
                    runtime_scalar_bindings);
                current_dependencies = graphLeafNodes(graph);
            };

            capture_runtime_scalar_write(detail::ConditionalGraphCaptureAccess::matmulAlphaHostRuntimeScalar(matmul));
            capture_runtime_scalar_write(detail::ConditionalGraphCaptureAccess::matmulBetaHostRuntimeScalar(matmul));
            captureIntoExistingGraph(graph, capture_stream, current_dependencies, [&]() {
                detail::ConditionalGraphCaptureAccess::runMatmulForConditionalGraphCapture(matmul, capture_stream);
            });
            current_dependencies = graphLeafNodes(graph);
            continue;
        }

        throw std::runtime_error(
            "Conditional CUDA graph capture encountered a host runtime scalar on an unsupported execution stage kind: " +
            StampedExecutionStage::kindToString(stage.kind));
    }

    if (detail::ConditionalGraphCaptureAccess::hasOutputMaterializations(plan)) {
        captureIntoExistingGraph(graph, capture_stream, current_dependencies, [&]() {
            detail::ConditionalGraphCaptureAccess::materializeOutputs(plan, capture_stream);
        });
        current_dependencies = graphLeafNodes(graph);
    }

    return current_dependencies;
}

static std::vector<cudaGraphNode_t> captureConditionalSetterIntoGraph(cudaGraphConditionalHandle conditional_handle,
                                                                     const Tensor& predicate,
                                                                     cudaGraph_t graph,
                                                                     Stream& capture_stream,
                                                                     const std::vector<cudaGraphNode_t>& dependencies) {
    captureIntoExistingGraph(graph, capture_stream, dependencies, [&]() {
        launchSetCudaGraphConditionalFromBool(conditional_handle, predicate, capture_stream);
    });
    return graphLeafNodes(graph);
}

static cudaGraphNode_t appendConditionalPlansIntoGraph(
    const StampedExecutionPlan& predicate_plan,
    const StampedExecutionPlan& then_plan,
    const StampedExecutionPlan& else_plan,
    cudaGraph_t graph,
    Stream& capture_stream,
    const std::vector<cudaGraphNode_t>& dependencies,
    std::vector<detail::ConditionalRuntimeScalarKernelBinding>& runtime_scalar_bindings) {
    Tensor predicate = predicate_plan.output();
    validateConditionalPredicateTensor(predicate);

    // A conditional predicate plan may legitimately contain no executable stages.
    // This is the normal shape of a backward conditional whose predicate was
    // retained from the real forward execution: predicate_plan.output() is the
    // saved BOOLEAN tensor itself, so there is nothing to recompute before the
    // setter reads it.  In that case predicate_leaves is simply the incoming
    // dependency set (possibly empty for a top-level conditional), and the
    // setter kernel is allowed to become a root node of this CUDA graph.
    std::vector<cudaGraphNode_t> predicate_leaves =
        appendPlanSequentiallyIntoGraph(predicate_plan, graph, capture_stream, runtime_scalar_bindings, dependencies);

    cudaGraphConditionalHandle conditional_handle{};
    CUDA_CHECK(cudaGraphConditionalHandleCreate(&conditional_handle, graph, 0, 0));

    std::vector<cudaGraphNode_t> setter_leaves =
        captureConditionalSetterIntoGraph(conditional_handle, predicate, graph, capture_stream, predicate_leaves);
    if (setter_leaves.empty()) {
        throw std::runtime_error("Graph-level conditional setter graph produced no CUDA graph leaf nodes.");
    }

    cudaGraphNodeParams conditional_params{};
    conditional_params.type = cudaGraphNodeTypeConditional;
    conditional_params.conditional.handle = conditional_handle;
    conditional_params.conditional.type = cudaGraphCondTypeIf;
    conditional_params.conditional.size = 2;

    cudaGraphNode_t conditional_node = nullptr;
    CUDA_CHECK(cudaGraphAddNode(
        &conditional_node, graph, setter_leaves.data(), nullptr, setter_leaves.size(), &conditional_params));

    if (conditional_params.conditional.phGraph_out == nullptr) {
        throw std::runtime_error("CUDA did not return body graphs for graph-level conditional node.");
    }

    (void)appendPlanSequentiallyIntoGraph(
        then_plan, conditional_params.conditional.phGraph_out[0], capture_stream, runtime_scalar_bindings);
    (void)appendPlanSequentiallyIntoGraph(
        else_plan, conditional_params.conditional.phGraph_out[1], capture_stream, runtime_scalar_bindings);
    return conditional_node;
}

struct BuiltConditionalCudaGraph {
    CudaGraphExecutable executable;
    std::vector<detail::ConditionalRuntimeScalarKernelBinding> runtime_scalar_bindings;
};

static BuiltConditionalCudaGraph buildConditionalCudaGraph(const StampedExecutionPlan& predicate_plan,
                                                            const StampedExecutionPlan& then_plan,
                                                            const StampedExecutionPlan& else_plan,
                                                            const Stream& stream) {
    Stream capture_stream(stream.getGpuNum());

    // Pre-create common library handles outside capture. Some stage types lazily create
    // cuDNN/cuBLAS handles from the stream; doing that while capture is active would make
    // the conditional graph path fragile.
    (void)capture_stream.getCudnnHandle();
    (void)capture_stream.getCublasHandle();

    cudaGraph_t root_graph = nullptr;
    CUDA_CHECK(cudaGraphCreate(&root_graph, 0));

    try {
        std::vector<detail::ConditionalRuntimeScalarKernelBinding> runtime_scalar_bindings;
        (void)appendConditionalPlansIntoGraph(
            predicate_plan, then_plan, else_plan, root_graph, capture_stream, {}, runtime_scalar_bindings);

        CudaGraph graph(root_graph, stream.getGpuNum(), false);
        root_graph = nullptr;
        // Runtime scalar bindings retain source-node handles, including handles from nested
        // conditional body graphs. Keep the captured source graph alive with the executable
        // for as long as those handles may be used by cudaGraphExecKernelNodeSetParams().
        CudaGraphExecutable executable = graph.instantiate(/*retainSourceGraph=*/true);
        executable.upload(capture_stream);
        return BuiltConditionalCudaGraph{
            .executable = std::move(executable),
            .runtime_scalar_bindings = std::move(runtime_scalar_bindings),
        };
    } catch (...) {
        if (root_graph != nullptr) {
            (void)cudaGraphDestroy(root_graph);
        }
        throw;
    }
}

StampedConditional::StampedConditional(std::shared_ptr<StampedExecutionPlan> predicate_plan,
                                       std::shared_ptr<StampedExecutionPlan> then_plan,
                                       std::shared_ptr<StampedExecutionPlan> else_plan,
                                       std::vector<std::string> output_names,
                                       const Stream& stream,
                                       bool defer_graph_build)
    : predicate_plan(std::move(predicate_plan)),
      then_plan(std::move(then_plan)),
      else_plan(std::move(else_plan)),
      output_names(std::move(output_names)),
      stream(stream) {
    if (!this->predicate_plan || !this->then_plan || !this->else_plan) {
        throw std::runtime_error("StampedConditional requires predicate, then, and else plans.");
    }
    if (this->output_names.empty()) {
        throw std::runtime_error("StampedConditional requires at least one output name.");
    }

    if (!defer_graph_build) {
        rebuildGraph();
    }
}

void StampedConditional::rebuildGraph() {
    BuiltConditionalCudaGraph built =
        buildConditionalCudaGraph(*predicate_plan, *then_plan, *else_plan, stream);
    conditional_graph = std::move(built.executable);
    runtime_scalar_kernel_bindings = std::move(built.runtime_scalar_bindings);
}

uint32_t StampedConditional::gpuNum() const {
    Tensor predicate = predicate_plan->output();
    if (predicate.getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU) {
        return static_cast<uint32_t>(predicate.getPlacement().getDeviceNum());
    }
    for (const std::string& name : output_names) {
        Tensor out = then_plan->output(name);
        if (out.getPlacement().getMemDevice() == TensorPlacement::MemDevices::GPU) {
            return static_cast<uint32_t>(out.getPlacement().getDeviceNum());
        }
    }
    return 0;
}

bool StampedConditional::requiresRuntimeScalars() const { return !runtimeScalarNames().empty(); }

std::unordered_set<std::string> StampedConditional::runtimeScalarNames() const {
    std::unordered_set<std::string> names = predicate_plan->runtimeScalarNames();
    std::unordered_set<std::string> then_names = then_plan->runtimeScalarNames();
    std::unordered_set<std::string> else_names = else_plan->runtimeScalarNames();
    names.insert(then_names.begin(), then_names.end());
    names.insert(else_names.begin(), else_names.end());
    return names;
}

void StampedConditional::run() { run({}); }

void StampedConditional::run(const std::unordered_map<std::string, float>& runtime_scalars) { runOn(stream, runtime_scalars); }

void StampedConditional::runOn(Stream& run_stream) const { runOn(run_stream, {}); }

void StampedConditional::runOn(Stream& run_stream, const std::unordered_map<std::string, float>& runtime_scalars) const {
    if (!conditional_graph.isInitialized()) {
        throw std::runtime_error(
            "StampedConditional execution graph was deferred for cross-plan state linking but was not rebuilt before runtime.");
    }
    const std::unordered_set<std::string> expected_names = runtimeScalarNames();
    for (const std::string& name : expected_names) {
        if (!runtime_scalars.contains(name)) {
            throw std::runtime_error("Missing value for runtime scalar: " + name +
                                     "  - if it was meant to be constant, use a constant scalar instead.");
        }
    }
    for (const auto& [name, _] : runtime_scalars) {
        if (!expected_names.contains(name)) {
            throw std::runtime_error("Unexpected runtime scalar override for graph-level conditional: " + name);
        }
    }

    for (detail::ConditionalRuntimeScalarKernelBinding& binding : runtime_scalar_kernel_bindings) {
        binding.launch_kernel_params = binding.template_kernel_params;
        for (uint32_t i = 0; i < binding.runtime_arguments.size(); ++i) {
            const detail::ConditionalRuntimeScalarKernelArgument& argument = binding.runtime_arguments[i];
            auto it = runtime_scalars.find(argument.name);
            if (it == runtime_scalars.end()) {
                throw std::runtime_error("Missing value for conditional runtime scalar kernel binding: " + argument.name);
            }
            binding.runtime_values[i] = it->second * argument.multiplier;
            binding.launch_kernel_params[argument.kernel_argument_index] = &binding.runtime_values[i];
        }

        if (binding.use_driver_api) {
            CUDA_KERNEL_NODE_PARAMS params = binding.driver_template_params;
            params.kernelParams = binding.launch_kernel_params.data();
            params.extra = nullptr;
            conditional_graph.setDriverKernelNodeParams(reinterpret_cast<CUgraphNode>(binding.source_node), params);
        } else {
            cudaKernelNodeParams params = binding.runtime_template_params;
            params.kernelParams = binding.launch_kernel_params.data();
            params.extra = nullptr;
            conditional_graph.setKernelNodeParams(binding.source_node, params);
        }
    }

    // CUDA snapshots executable-node parameters for each cudaGraphLaunch. Thor's network scheduler
    // calls this method from a single host thread, so patching and enqueueing the launch are one
    // ordered scheduling operation while previously enqueued launches retain their own scalar values.
    conditional_graph.launch(run_stream);
}

static std::unordered_set<std::string> runtimeScalarNamesForStage(const StampedExecutionStage& stage) {
    std::unordered_set<std::string> stage_names;
    if (stage.kind == StampedExecutionStage::Kind::FusedKernel && stage.kernel != nullptr && stage.kernel->requiresRuntimeScalars()) {
        stage_names = stage.kernel->runtimeScalarNames();
    } else if (stage.kind == StampedExecutionStage::Kind::PaddedRaggedPointwise &&
               stage.padded_ragged_pointwise != nullptr && stage.padded_ragged_pointwise->requiresRuntimeScalars()) {
        stage_names = stage.padded_ragged_pointwise->runtimeScalarNames();
    } else if (stage.kind == StampedExecutionStage::Kind::CudaKernel && stage.cuda_kernel != nullptr &&
               stage.cuda_kernel->requiresRuntimeScalars()) {
        stage_names = stage.cuda_kernel->runtimeScalarNames();
    } else if (stage.kind == StampedExecutionStage::Kind::Matmul && stage.matmul != nullptr) {
        if (stage.matmul->alphaRuntimeName().has_value()) {
            stage_names.insert(*stage.matmul->alphaRuntimeName());
        }
        if (stage.matmul->betaRuntimeName().has_value()) {
            stage_names.insert(*stage.matmul->betaRuntimeName());
        }
    } else if (stage.kind == StampedExecutionStage::Kind::Conditional && stage.conditional != nullptr &&
               stage.conditional->requiresRuntimeScalars()) {
        stage_names = stage.conditional->runtimeScalarNames();
    }
    return stage_names;
}

namespace {
const StampedConditional& retainedStateConditional(const StampedExecutionPlan& plan,
                                                   const std::vector<StampedExecutionStage>& steps) {
    (void)plan;
    if (steps.size() != 1 || steps.front().kind != StampedExecutionStage::Kind::Conditional ||
        steps.front().conditional == nullptr) {
        throw std::runtime_error(
            "Branch-qualified retained-forward lookup requires a graph-level conditional execution plan.");
    }
    return *steps.front().conditional;
}
}  // namespace

Tensor StampedExecutionPlan::retainedForwardValue(const std::vector<uint8_t>& conditional_branch_path,
                                                  uint32_t logical_node_index) const {
    if (conditional_branch_path.empty()) {
        return retainedForwardValue(logical_node_index);
    }
    const StampedConditional& conditional = retainedStateConditional(*this, steps);
    std::vector<uint8_t> remaining(conditional_branch_path.begin() + 1, conditional_branch_path.end());
    if (conditional_branch_path.front() == 0) {
        return conditional.thenPlan().retainedForwardValue(remaining, logical_node_index);
    }
    if (conditional_branch_path.front() == 1) {
        return conditional.elsePlan().retainedForwardValue(remaining, logical_node_index);
    }
    throw std::runtime_error("Conditional retained-forward path contains an invalid child selector.");
}

Tensor StampedExecutionPlan::retainedForwardEpilogueAux(const std::vector<uint8_t>& conditional_branch_path,
                                                        uint32_t logical_node_index) const {
    if (conditional_branch_path.empty()) {
        return retainedForwardEpilogueAux(logical_node_index);
    }
    const StampedConditional& conditional = retainedStateConditional(*this, steps);
    std::vector<uint8_t> remaining(conditional_branch_path.begin() + 1, conditional_branch_path.end());
    if (conditional_branch_path.front() == 0) {
        return conditional.thenPlan().retainedForwardEpilogueAux(remaining, logical_node_index);
    }
    if (conditional_branch_path.front() == 1) {
        return conditional.elsePlan().retainedForwardEpilogueAux(remaining, logical_node_index);
    }
    throw std::runtime_error("Conditional retained-forward path contains an invalid child selector.");
}

Tensor StampedExecutionPlan::retainedConditionalPredicate(
    const std::vector<uint8_t>& conditional_branch_path) const {
    const StampedConditional& conditional = retainedStateConditional(*this, steps);
    if (conditional_branch_path.empty()) {
        return conditional.predicatePlan().output();
    }

    std::vector<uint8_t> remaining(conditional_branch_path.begin() + 1, conditional_branch_path.end());
    if (conditional_branch_path.front() == 0) {
        return conditional.thenPlan().retainedConditionalPredicate(remaining);
    }
    if (conditional_branch_path.front() == 1) {
        return conditional.elsePlan().retainedConditionalPredicate(remaining);
    }
    throw std::runtime_error("Conditional retained-forward path contains an invalid child selector.");
}

std::vector<RetainedAttentionForwardValues> StampedExecutionPlan::retainAttentionForwardValuesForBackward() {
    std::vector<RetainedAttentionForwardValues> retained;
    for (const StampedExecutionStage& stage : steps) {
        if (stage.kind != StampedExecutionStage::Kind::Attention) {
            continue;
        }
        if (stage.attention == nullptr) {
            throw std::runtime_error("Attention execution stage is missing its stamped Attention forward operation.");
        }

        stage.attention->retainForwardStateForBackward();
        RetainedAttentionForwardValues values{
            .q = stage.attention->getQueryTensor(),
            .k = stage.attention->getKeyTensor(),
            .v = stage.attention->getValueTensor(),
            .o = stage.attention->getOutputTensor(),
            .forward_state = stage.attention->getForwardState(),
        };
        if (!values.complete()) {
            throw std::runtime_error("Attention forward retention did not produce complete Q/K/V/O/stats state.");
        }
        if (!(values.forward_state->output == values.o)) {
            throw std::runtime_error("Attention forward retention did not preserve the physical SDPA output tensor identity.");
        }
        retained.push_back(std::move(values));
    }
    return retained;
}

void StampedExecutionPlan::linkAttentionBackwardStatesFrom(const StampedExecutionPlan& forward_plan) {
    for (const StampedExecutionStage& backward_stage : steps) {
        if (backward_stage.kind == StampedExecutionStage::Kind::Conditional && backward_stage.conditional != nullptr) {
            const StampedConditional& forward_conditional = retainedStateConditional(forward_plan, forward_plan.steps);
            backward_stage.conditional->thenPlan().linkAttentionBackwardStatesFrom(forward_conditional.thenPlan());
            backward_stage.conditional->elsePlan().linkAttentionBackwardStatesFrom(forward_conditional.elsePlan());
            continue;
        }
        if (backward_stage.kind != StampedExecutionStage::Kind::AttentionBackward ||
            backward_stage.attention_backward == nullptr) {
            continue;
        }
        bool linked = false;
        for (const StampedExecutionStage& forward_stage : forward_plan.steps) {
            if (forward_stage.kind != StampedExecutionStage::Kind::Attention || forward_stage.attention == nullptr) {
                continue;
            }
            if (backward_stage.attention_backward->tryLinkForwardStateFrom(forward_stage.attention)) {
                linked = true;
                break;
            }
        }
        if (!linked) {
            throw std::runtime_error(
                "Attention backward stage could not find the matching retained real-forward state provider.");
        }
    }
}

void StampedExecutionPlan::linkLayerNormBackwardStatesFrom(const StampedExecutionPlan& forward_plan) {
    for (const StampedExecutionStage& backward_stage : steps) {
        if (backward_stage.kind == StampedExecutionStage::Kind::Conditional && backward_stage.conditional != nullptr) {
            const StampedConditional& forward_conditional = retainedStateConditional(forward_plan, forward_plan.steps);
            backward_stage.conditional->thenPlan().linkLayerNormBackwardStatesFrom(forward_conditional.thenPlan());
            backward_stage.conditional->elsePlan().linkLayerNormBackwardStatesFrom(forward_conditional.elsePlan());
            continue;
        }
        if (backward_stage.kind != StampedExecutionStage::Kind::LayerNormBackward ||
            backward_stage.layer_norm_backward == nullptr) continue;
        bool linked = false;
        for (const StampedExecutionStage& forward_stage : forward_plan.steps) {
            if (forward_stage.kind != StampedExecutionStage::Kind::LayerNorm || forward_stage.layer_norm == nullptr) continue;
            if (backward_stage.layer_norm_backward->tryLinkForwardStateFrom(forward_stage.layer_norm)) {
                linked = true;
                break;
            }
        }
        if (!linked) {
            throw std::runtime_error(
                "LayerNorm backward could not find its matching real training-forward state provider.");
        }
    }
}

void StampedExecutionPlan::linkReduceMinMaxBackwardWinnersFrom(const StampedExecutionPlan& forward_plan) {
    for (const StampedExecutionStage& backward_stage : steps) {
        if (backward_stage.kind == StampedExecutionStage::Kind::Conditional && backward_stage.conditional != nullptr) {
            const StampedConditional& forward_conditional = retainedStateConditional(forward_plan, forward_plan.steps);
            backward_stage.conditional->thenPlan().linkReduceMinMaxBackwardWinnersFrom(forward_conditional.thenPlan());
            backward_stage.conditional->elsePlan().linkReduceMinMaxBackwardWinnersFrom(forward_conditional.elsePlan());
            continue;
        }
        if (backward_stage.kind != StampedExecutionStage::Kind::ReduceMinMaxBackward ||
            backward_stage.reduce_minmax_backward == nullptr) {
            continue;
        }
        for (const StampedExecutionStage& forward_stage : forward_plan.steps) {
            if (forward_stage.kind == StampedExecutionStage::Kind::Reduction && forward_stage.reduction != nullptr) {
                if (backward_stage.reduce_minmax_backward->tryLinkForwardWinnersFrom(forward_stage.reduction)) {
                    break;
                }
            } else if (forward_stage.kind == StampedExecutionStage::Kind::SegmentedReduction &&
                       forward_stage.segmented_reduction != nullptr) {
                if (backward_stage.reduce_minmax_backward->tryLinkForwardWinnersFrom(forward_stage.segmented_reduction)) {
                    break;
                }
            }
        }
    }
}

std::vector<std::pair<bool, bool>> StampedExecutionPlan::reduceMinMaxBackwardRoutes() const {
    std::vector<std::pair<bool, bool>> routes;
    for (const StampedExecutionStage& stage : steps) {
        if (stage.kind == StampedExecutionStage::Kind::ReduceMinMaxBackward && stage.reduce_minmax_backward != nullptr) {
            routes.emplace_back(stage.reduce_minmax_backward->readsForwardWinners(),
                                stage.reduce_minmax_backward->writesGradientInOnePass());
        }
    }
    return routes;
}

void StampedExecutionPlan::linkRmsNormBackwardStatesFrom(const StampedExecutionPlan& forward_plan) {
    for (const StampedExecutionStage& backward_stage : steps) {
        if (backward_stage.kind == StampedExecutionStage::Kind::Conditional && backward_stage.conditional != nullptr) {
            const StampedConditional& forward_conditional = retainedStateConditional(forward_plan, forward_plan.steps);
            backward_stage.conditional->thenPlan().linkRmsNormBackwardStatesFrom(forward_conditional.thenPlan());
            backward_stage.conditional->elsePlan().linkRmsNormBackwardStatesFrom(forward_conditional.elsePlan());
            continue;
        }
        if (backward_stage.kind != StampedExecutionStage::Kind::RmsNormBackward || backward_stage.rms_norm_backward == nullptr) {
            continue;
        }
        bool linked = false;
        for (const StampedExecutionStage& forward_stage : forward_plan.steps) {
            if (forward_stage.kind != StampedExecutionStage::Kind::RmsNorm || forward_stage.rms_norm == nullptr) {
                continue;
            }
            if (backward_stage.rms_norm_backward->tryLinkForwardStateFrom(forward_stage.rms_norm)) {
                linked = true;
                break;
            }
        }
        if (!linked) {
            throw std::runtime_error(
                "RMSNorm backward stage could not find a matching forward RMSNorm state provider in the linked forward plan.");
        }
    }
}

void StampedExecutionPlan::rebuildConditionalGraphsAfterCrossPlanLinking() {
    for (const StampedExecutionStage& stage : steps) {
        if (stage.kind != StampedExecutionStage::Kind::Conditional || stage.conditional == nullptr) {
            continue;
        }
        stage.conditional->thenPlan().rebuildConditionalGraphsAfterCrossPlanLinking();
        stage.conditional->elsePlan().rebuildConditionalGraphsAfterCrossPlanLinking();
        stage.conditional->rebuildGraph();
    }
}

bool StampedExecutionPlan::requiresRuntimeScalars() const { return !runtimeScalarNames().empty(); }

std::unordered_set<std::string> StampedExecutionPlan::runtimeScalarNames() const {
    std::unordered_set<std::string> names;
    for (const StampedExecutionStage& stage : steps) {
        std::unordered_set<std::string> stage_names = runtimeScalarNamesForStage(stage);
        names.insert(stage_names.begin(), stage_names.end());
    }
    return names;
}

void StampedExecutionPlan::materializeOutputsOn(Stream& run_stream) const {
    for (const StampedOutputMaterialization& materialization : output_materializations)
        launchCopyToDense(materialization.plan, materialization.source, materialization.destination, run_stream);
}

detail::StampedExecutionSchedule detail::buildStampedExecutionSchedule(const std::vector<StampedExecutionStage>& steps,
                                                                        uint32_t caller_gpu_num) {
    StampedExecutionSchedule schedule;
    schedule.stage_lane_indices.resize(steps.size());
    schedule.stage_has_downstream_dependency.assign(steps.size(), false);
    schedule.stage_needs_completion_event.assign(steps.size(), false);
    schedule.lane_gpu_nums.push_back(caller_gpu_num);

    if (steps.empty()) {
        return schedule;
    }

    std::vector<std::vector<uint32_t>> children(steps.size());
    for (uint32_t stage_idx = 0; stage_idx < steps.size(); ++stage_idx) {
        for (uint32_t dep_stage_idx : steps[stage_idx].dependency_stage_indices) {
            if (dep_stage_idx >= stage_idx) {
                throw std::runtime_error(
                    "StampedExecutionPlan::runOn requires dependency_stage_indices to be topologically ordered.");
            }
            children[dep_stage_idx].push_back(stage_idx);
        }
    }

    // At a fork, exactly one child continues on the producer's lane. Other children receive new lanes and therefore
    // may execute concurrently. Prefer the first same-GPU child so a normal linear chain never leaves its stream.
    std::vector<std::optional<uint32_t>> continuation_child(steps.size());
    for (uint32_t stage_idx = 0; stage_idx < steps.size(); ++stage_idx) {
        for (uint32_t child_idx : children[stage_idx]) {
            if (steps[child_idx].gpu_num == steps[stage_idx].gpu_num) {
                continuation_child[stage_idx] = child_idx;
                break;
            }
        }
    }

    bool caller_root_claimed = false;
    for (uint32_t stage_idx = 0; stage_idx < steps.size(); ++stage_idx) {
        const StampedExecutionStage& stage = steps[stage_idx];

        // Thor deliberately keeps each operation-local cuDNN Frontend convolution
        // plan on its stamping execution domain. Do not migrate these stages to helper
        // lanes after placement; this is an ownership/scheduling policy rather than an
        // assertion that cuDNN plans are intrinsically bound to their creation handle.
        // Cross-stream dependencies still use events.
        if (stage.requiresStampedStream()) {
            if (stage.gpu_num != caller_gpu_num) {
                throw std::runtime_error(
                    "Stamped cuDNN convolution stage cannot be scheduled on a different GPU from its stamping Stream.");
            }
            schedule.stage_lane_indices[stage_idx] = 0;
            if (stage.dependency_stage_indices.empty()) {
                caller_root_claimed = true;
            }
            continue;
        }

        std::optional<uint32_t> inherited_lane;
        for (uint32_t dep_stage_idx : stage.dependency_stage_indices) {
            if (!continuation_child[dep_stage_idx].has_value() ||
                continuation_child[dep_stage_idx].value() != stage_idx ||
                steps[dep_stage_idx].gpu_num != stage.gpu_num) {
                continue;
            }

            const uint32_t candidate_lane = schedule.stage_lane_indices[dep_stage_idx];
            if (!inherited_lane.has_value() || candidate_lane == 0) {
                inherited_lane = candidate_lane;
            }
            if (candidate_lane == 0) {
                break;
            }
        }

        if (inherited_lane.has_value()) {
            schedule.stage_lane_indices[stage_idx] = inherited_lane.value();
            continue;
        }

        if (stage.dependency_stage_indices.empty() && !caller_root_claimed && stage.gpu_num == caller_gpu_num) {
            schedule.stage_lane_indices[stage_idx] = 0;
            caller_root_claimed = true;
            continue;
        }

        schedule.stage_lane_indices[stage_idx] = static_cast<uint32_t>(schedule.lane_gpu_nums.size());
        schedule.lane_gpu_nums.push_back(stage.gpu_num);
    }

    for (uint32_t stage_idx = 0; stage_idx < steps.size(); ++stage_idx) {
        if (steps[stage_idx].dependency_stage_indices.empty() && schedule.stage_lane_indices[stage_idx] != 0) {
            schedule.needs_caller_ready_event = true;
        }
        for (uint32_t dep_stage_idx : steps[stage_idx].dependency_stage_indices) {
            schedule.stage_has_downstream_dependency[dep_stage_idx] = true;
            if (schedule.stage_lane_indices[dep_stage_idx] != schedule.stage_lane_indices[stage_idx]) {
                schedule.stage_needs_completion_event[dep_stage_idx] = true;
            }
        }
    }
    for (uint32_t stage_idx = 0; stage_idx < steps.size(); ++stage_idx) {
        if (!schedule.stage_has_downstream_dependency[stage_idx] && schedule.stage_lane_indices[stage_idx] != 0) {
            schedule.stage_needs_completion_event[stage_idx] = true;
        }
    }

    return schedule;
}

void StampedExecutionPlan::run() { runOn(stream); }

void StampedExecutionPlan::run(const std::unordered_map<std::string, float>& runtime_scalars) { runOn(stream, runtime_scalars); }

void StampedExecutionPlan::runOn(Stream& run_stream) const { runOn(run_stream, {}); }

void StampedExecutionPlan::runOn(Stream& run_stream, const std::unordered_map<std::string, float>& runtime_scalars) const {
    if (uses_stream_plan_temporaries && run_stream != stream) {
        throw std::runtime_error(
            "StampedExecutionPlan whose temporaries live in its stamping stream's plan-temporary arena must run on that "
            "stream: plans on other streams could overwrite them while it runs.");
    }
    if (steps.empty()) {
        materializeOutputsOn(run_stream);
        return;
    }

    if (run_stream != stream) {
        for (const StampedExecutionStage& stage : steps) {
            if (stage.requiresStampedStream()) {
                throw std::runtime_error(
                    "StampedExecutionPlan containing cuDNN Frontend convolution must run on the same Stream used for "
                    "stamping because Thor keeps operation-local convolution execution state in that stamping domain.");
            }
        }
    }

    // The overwhelmingly common single-stage plan needs no DAG scheduler at runtime. Runtime-scalar plans retain the
    // general path so their override validation semantics remain unchanged.
    if (steps.size() == 1 && steps.front().dependency_stage_indices.empty() && runtime_scalars.empty()) {
        steps.front().runOn(run_stream);
        materializeOutputsOn(run_stream);
        return;
    }

    // A single fused-kernel stage on the caller's GPU, given exactly the runtime scalars it takes (an optimizer
    // update, every batch), runs on the caller's values directly: the general path below copies every name into three
    // containers a launch, and here it would hand the stage the same values on the same stream. A missing or extra
    // name takes the general path, which reports it as it always has.
    if (steps.size() == 1 && steps.front().dependency_stage_indices.empty()) {
        const StampedExecutionStage& only_stage = steps.front();
        if (only_stage.kind == StampedExecutionStage::Kind::FusedKernel && only_stage.kernel != nullptr &&
            only_stage.gpu_num == static_cast<uint32_t>(run_stream.getGpuNum()) &&
            only_stage.kernel->takesExactlyRuntimeScalars(runtime_scalars)) {
            only_stage.runOn(run_stream, runtime_scalars);
            materializeOutputsOn(run_stream);
            return;
        }
    }

    std::optional<detail::StampedExecutionSchedule> alternate_schedule;
    const detail::StampedExecutionSchedule* schedule_ptr = &execution_schedule;
    if (run_stream.getGpuNum() != stream.getGpuNum()) {
        alternate_schedule = detail::buildStampedExecutionSchedule(steps, static_cast<uint32_t>(run_stream.getGpuNum()));
        schedule_ptr = &alternate_schedule.value();
    }
    const detail::StampedExecutionSchedule& schedule = *schedule_ptr;

    // No branch means no scheduler: CUDA stream ordering is the entire dependency mechanism. This is the normal path
    // for a linear multi-stage expression and intentionally performs no helper-stream lookup or event bookkeeping.
    if (schedule.lane_gpu_nums.size() == 1) {
        std::unordered_set<std::string> consumed_runtime_scalar_names;
        for (const StampedExecutionStage& stage : steps) {
            std::unordered_map<std::string, float> stage_runtime_scalars;
            if (!runtime_scalars.empty()) {
                std::unordered_set<std::string> needed_names = runtimeScalarNamesForStage(stage);
                if (!needed_names.empty()) {
                    stage_runtime_scalars.reserve(needed_names.size());
                    for (const std::string& name : needed_names) {
                        auto it = runtime_scalars.find(name);
                        if (it == runtime_scalars.end()) {
                            throw std::runtime_error(
                                "Missing value for runtime scalar: " + name +
                                "  - if it was meant to be constant, use a constant scalar instead.");
                        }
                        stage_runtime_scalars.emplace(name, it->second);
                        consumed_runtime_scalar_names.insert(name);
                    }
                }
            }

            if (stage_runtime_scalars.empty())
                stage.runOn(run_stream);
            else
                stage.runOn(run_stream, stage_runtime_scalars);
        }

        for (const auto& [name, _] : runtime_scalars) {
            if (!consumed_runtime_scalar_names.contains(name)) {
                throw std::runtime_error("Unexpected runtime scalar override for stamped execution plan: " + name);
            }
        }
        materializeOutputsOn(run_stream);
        return;
    }

    std::vector<Stream> lane_streams;
    lane_streams.reserve(schedule.lane_gpu_nums.size());
    lane_streams.push_back(run_stream);
    for (uint32_t lane_idx = 1; lane_idx < schedule.lane_gpu_nums.size(); ++lane_idx) {
        lane_streams.push_back(Expression::getNextHelperStream(schedule.lane_gpu_nums[lane_idx]));
    }

    size_t expected_event_count = schedule.needs_caller_ready_event ? 1 : 0;
    for (bool needs_event : schedule.stage_needs_completion_event) {
        expected_event_count += needs_event ? 1 : 0;
    }

    ReusableEventLeases event_leases(expected_event_count);
    std::optional<Event> caller_stream_ready;
    if (schedule.needs_caller_ready_event) {
        caller_stream_ready = event_leases.acquire(static_cast<uint32_t>(run_stream.getGpuNum()));
        run_stream.putEvent(caller_stream_ready.value());
    }

    std::vector<std::optional<Event>> completion_events(steps.size());
    std::unordered_set<std::string> consumed_runtime_scalar_names;

    for (uint32_t stage_idx = 0; stage_idx < steps.size(); ++stage_idx) {
        const StampedExecutionStage& stage = steps[stage_idx];
        Stream& launch_stream_ref = lane_streams[schedule.stage_lane_indices[stage_idx]];

        if (stage.dependency_stage_indices.empty() && schedule.stage_lane_indices[stage_idx] != 0) {
            THOR_THROW_IF_FALSE(caller_stream_ready.has_value());
            launch_stream_ref.waitEvent(caller_stream_ready.value());
        }

        for (uint32_t dep_stage_idx : stage.dependency_stage_indices) {
            Stream& dependency_stream = lane_streams[schedule.stage_lane_indices[dep_stage_idx]];
            if (launch_stream_ref == dependency_stream) {
                continue;
            }
            if (!completion_events[dep_stage_idx].has_value()) {
                throw std::runtime_error("StampedExecutionPlan::runOn missing completion event for cross-stream dependency stage.");
            }
            launch_stream_ref.waitEvent(completion_events[dep_stage_idx].value());
        }

        std::unordered_map<std::string, float> stage_runtime_scalars;
        if (!runtime_scalars.empty()) {
            std::unordered_set<std::string> needed_names = runtimeScalarNamesForStage(stage);
            if (!needed_names.empty()) {
                stage_runtime_scalars.reserve(needed_names.size());
                for (const std::string& name : needed_names) {
                    auto it = runtime_scalars.find(name);
                    if (it == runtime_scalars.end()) {
                        throw std::runtime_error("Missing value for runtime scalar: " + name +
                                                 "  - if it was meant to be constant, use a constant scalar instead.");
                    }
                    stage_runtime_scalars.emplace(name, it->second);
                    consumed_runtime_scalar_names.insert(name);
                }
            }
        }

        if (stage_runtime_scalars.empty())
            stage.runOn(launch_stream_ref);
        else
            stage.runOn(launch_stream_ref, stage_runtime_scalars);

        if (schedule.stage_needs_completion_event[stage_idx]) {
            completion_events[stage_idx] = event_leases.acquire(stage.gpu_num);
            launch_stream_ref.putEvent(completion_events[stage_idx].value());
        }
    }

    for (const auto& [name, _] : runtime_scalars) {
        if (!consumed_runtime_scalar_names.contains(name)) {
            throw std::runtime_error("Unexpected runtime scalar override for stamped execution plan: " + name);
        }
    }

    // Only terminal helper work needs an explicit final join. Helper branches that rejoin a caller-stream stage have
    // already been transitively joined by that stage's cross-stream dependency wait.
    for (uint32_t stage_idx = 0; stage_idx < steps.size(); ++stage_idx) {
        Stream& launch_stream_ref = lane_streams[schedule.stage_lane_indices[stage_idx]];
        if (schedule.stage_has_downstream_dependency[stage_idx] || launch_stream_ref == run_stream) {
            continue;
        }
        THOR_THROW_IF_FALSE(completion_events[stage_idx].has_value());
        run_stream.waitEvent(completion_events[stage_idx].value());
    }

    materializeOutputsOn(run_stream);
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

static cudnnDataType_t toCudnnSoftmaxDataType(DataType dtype) {
    switch (dtype) {
        case DataType::FP32:
            return CUDNN_DATA_FLOAT;

        case DataType::FP16:
            return CUDNN_DATA_HALF;

        case DataType::BF16:
            return CUDNN_DATA_BFLOAT16;

        case DataType::FP8_E4M3:
            return CUDNN_DATA_FP8_E4M3;

        case DataType::FP8_E5M2:
            return CUDNN_DATA_FP8_E5M2;

        default:
            throw std::runtime_error("toCudnnSoftmaxDataType: unsupported DataType value " + std::to_string(static_cast<int>(dtype)));
    }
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

static cudnnTensorDescriptor_t createCudnnSoftmaxTensorDescriptor(std::vector<uint64_t> dims, DataType dtype) {
    while (dims.size() < 4)
        dims.push_back(1);
    if (dims.size() > 8)
        throw std::runtime_error("cuDNN softmax tensor descriptors support rank <= 8.");

    std::vector<int> cudnn_dims(dims.begin(), dims.end());
    std::vector<int> strides(cudnn_dims.size());
    strides.back() = 1;
    for (int i = static_cast<int>(cudnn_dims.size()) - 2; i >= 0; --i)
        strides[i] = strides[i + 1] * cudnn_dims[i + 1];

    cudnnTensorDescriptor_t desc;
    CUDNN_CHECK(cudnnCreateTensorDescriptor(&desc));
    CUDNN_CHECK(
        cudnnSetTensorNdDescriptor(desc, toCudnnSoftmaxDataType(dtype), static_cast<int>(cudnn_dims.size()), cudnn_dims.data(), strides.data()));
    return desc;
}

static fe::DataType_t toFrontendDataType(DataType dtype) {
    switch (dtype) {
        case DataType::FP32:
        case DataType::TF32:
            // cuDNN represents both strict FP32 and TF32 convolution compute with
            // FLOAT graph compute. Thor distinguishes the two through execution-plan
            // numerical-note filtering below; TF32 is never a storage dtype.
            return fe::DataType_t::FLOAT;
        case DataType::FP16:
            return fe::DataType_t::HALF;
        case DataType::BF16:
            return fe::DataType_t::BFLOAT16;
        case DataType::FP8_E4M3:
            return fe::DataType_t::FP8_E4M3;
        case DataType::FP8_E5M2:
            return fe::DataType_t::FP8_E5M2;
        case DataType::INT32:
            return fe::DataType_t::INT32;
        case DataType::INT64:
            return fe::DataType_t::INT64;
        default:
            throw std::runtime_error("Unsupported dtype for cuDNN Frontend convolution: " + TensorDescriptor::getElementTypeName(dtype));
    }
}

static std::vector<int64_t> toFrontendInt64Vector(const std::vector<uint64_t>& dims, const char* what) {
    std::vector<int64_t> out;
    out.reserve(dims.size());
    for (uint64_t dim : dims) {
        if (dim > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
            throw std::runtime_error(std::string(what) + " dimension exceeds cuDNN Frontend int64 descriptor limit.");
        }
        out.push_back(static_cast<int64_t>(dim));
    }
    return out;
}

static std::vector<int64_t> packedFrontendStrides(const std::vector<int64_t>& dims) {
    std::vector<int64_t> strides(dims.size(), 1);
    for (int64_t i = static_cast<int64_t>(dims.size()) - 2; i >= 0; --i) {
        strides[static_cast<size_t>(i)] = strides[static_cast<size_t>(i + 1)] * dims[static_cast<size_t>(i + 1)];
    }
    return strides;
}

static std::shared_ptr<fe::graph::Tensor_attributes> createFrontendConvolutionTensor(const std::shared_ptr<fe::graph::Graph>& graph,
                                                                                     const std::string& name,
                                                                                     int64_t uid,
                                                                                     const std::vector<uint64_t>& dims,
                                                                                     DataType dtype) {
    const std::vector<int64_t> frontend_dims = toFrontendInt64Vector(dims, name.c_str());
    return graph->tensor(fe::graph::Tensor_attributes()
                             .set_name(name)
                             .set_uid(uid)
                             .set_dim(frontend_dims)
                             .set_stride(packedFrontendStrides(frontend_dims))
                             .set_data_type(toFrontendDataType(dtype)));
}

static void setFrontendConvolutionOutputTensor(std::shared_ptr<fe::graph::Tensor_attributes>& tensor,
                                               const std::string& name,
                                               int64_t uid,
                                               const std::vector<uint64_t>& dims,
                                               DataType dtype) {
    const std::vector<int64_t> frontend_dims = toFrontendInt64Vector(dims, name.c_str());
    tensor->set_output(true)
        .set_name(name)
        .set_uid(uid)
        .set_dim(frontend_dims)
        .set_stride(packedFrontendStrides(frontend_dims))
        .set_data_type(toFrontendDataType(dtype));
}

static void validateConv3dSpatial(const ConvolutionSpatial3d& spatial) {
    if (spatial.stride_d <= 0 || spatial.stride_h <= 0 || spatial.stride_w <= 0) {
        throw std::runtime_error("Conv3D spatial descriptor stride must be positive.");
    }
    if (spatial.dilation_d <= 0 || spatial.dilation_h <= 0 || spatial.dilation_w <= 0) {
        throw std::runtime_error("Conv3D spatial descriptor dilation must be positive.");
    }
    if (spatial.pre_padding_d < 0 || spatial.pre_padding_h < 0 || spatial.pre_padding_w < 0 ||
        spatial.post_padding_d < 0 || spatial.post_padding_h < 0 || spatial.post_padding_w < 0) {
        throw std::runtime_error("Conv3D spatial descriptor padding must be non-negative.");
    }
}

static std::vector<int64_t> convolutionFrontendPrePadding(const ConvolutionSpatial3d& spatial) {
    return {static_cast<int64_t>(spatial.pre_padding_d),
            static_cast<int64_t>(spatial.pre_padding_h),
            static_cast<int64_t>(spatial.pre_padding_w)};
}

static std::vector<int64_t> convolutionFrontendPostPadding(const ConvolutionSpatial3d& spatial) {
    return {static_cast<int64_t>(spatial.post_padding_d),
            static_cast<int64_t>(spatial.post_padding_h),
            static_cast<int64_t>(spatial.post_padding_w)};
}

static std::vector<int64_t> convolutionFrontendPrePadding(const ConvolutionSpatial2d& spatial) {
    return {static_cast<int64_t>(spatial.pre_padding_h), static_cast<int64_t>(spatial.pre_padding_w)};
}

static std::vector<int64_t> convolutionFrontendPostPadding(const ConvolutionSpatial2d& spatial) {
    return {static_cast<int64_t>(spatial.post_padding_h), static_cast<int64_t>(spatial.post_padding_w)};
}

static std::vector<int64_t> convolutionFrontendStrides(const ConvolutionSpatial3d& spatial) {
    return {static_cast<int64_t>(spatial.stride_d),
            static_cast<int64_t>(spatial.stride_h),
            static_cast<int64_t>(spatial.stride_w)};
}

static std::vector<int64_t> convolutionFrontendStrides(const ConvolutionSpatial2d& spatial) {
    return {static_cast<int64_t>(spatial.stride_h), static_cast<int64_t>(spatial.stride_w)};
}

static std::vector<int64_t> convolutionFrontendDilations(const ConvolutionSpatial3d& spatial) {
    return {static_cast<int64_t>(spatial.dilation_d),
            static_cast<int64_t>(spatial.dilation_h),
            static_cast<int64_t>(spatial.dilation_w)};
}

static std::vector<int64_t> convolutionFrontendDilations(const ConvolutionSpatial2d& spatial) {
    return {static_cast<int64_t>(spatial.dilation_h), static_cast<int64_t>(spatial.dilation_w)};
}

static void checkFrontendStatus(cudnn_frontend::error_t status, const std::string& message) {
    if (!status.is_good()) {
        throw std::runtime_error(message + ": " + status.get_message());
    }
}

static void buildFrontendConvolutionCandidatePlans(fe::graph::Graph& graph,
                                                   const Stream& stream,
                                                   const char* op_name,
                                                   DataType compute_dtype,
                                                   DataType lhs_dtype,
                                                   DataType rhs_dtype) {
    ScopedGpu scopedGpu(stream.getGpuNum());
    checkFrontendStatus(graph.validate(), std::string("Failed to validate cuDNN Frontend ") + op_name + " graph");
    checkFrontendStatus(graph.build_operation_graph(stream.getCudnnHandle()),
                        std::string("Failed to build cuDNN Frontend ") + op_name + " operation graph");
    checkFrontendStatus(graph.create_execution_plans({fe::HeurMode_t::A, fe::HeurMode_t::B, fe::HeurMode_t::FALLBACK}),
                        std::string("Failed to enumerate cuDNN Frontend ") + op_name + " execution plans");
    // Numerical-note policy (owner's decision, 2026-11-29):
    // - NONDETERMINISTIC engines (atomic split-K, mostly backward-filter) are allowed: Thor accepts library results
    //   that are not bitwise identical run to run when they are faster. Every winner still passes Thor's independent
    //   full-output oracle, which is what guards against cuDNN engines that return wrong answers.
    // - FP32 compute may use TF32 tensor cores (TENSOR_CORE is allowed), as TF32 compute always could. Neither may
    //   down-convert FP32 storage to FP16/BF16 or reduce below FP32 precision.
    // - FP16/BF16/FP8 storage with FP32 accumulation may use tensor cores, but not reduced-precision reduction.
    const bool fp32_compute_contract = compute_dtype == DataType::FP32 || compute_dtype == DataType::TF32;
    const bool any_operand_fp32 = lhs_dtype == DataType::FP32 || rhs_dtype == DataType::FP32;
    if (compute_dtype == DataType::TF32 || (fp32_compute_contract && any_operand_fp32)) {
        graph.deselect_numeric_notes(
            {fe::NumericalNote_t::DOWN_CONVERT_INPUTS, fe::NumericalNote_t::REDUCED_PRECISION_REDUCTION});
    } else if (fp32_compute_contract) {
        graph.deselect_numeric_notes({fe::NumericalNote_t::REDUCED_PRECISION_REDUCTION});
    }
    checkFrontendStatus(graph.check_support(stream.getCudnnHandle()),
                        std::string("Failed to check support for cuDNN Frontend ") + op_name + " execution plans");
}

namespace {
constexpr int kConvolutionAutotuneWarmupIterations = 2;
constexpr int kConvolutionAutotuneTimedIterations = 10;
constexpr int kConvolutionAutotuneMaxRotationSlots = kConvolutionAutotuneWarmupIterations + kConvolutionAutotuneTimedIterations;
constexpr int64_t kConvolutionAutotuneMaxCandidatePlans = 16;

// The contest's candidate cap: kConvolutionAutotuneMaxCandidatePlans, or THOR_CONVOLUTION_AUTOTUNE_MAX_CANDIDATES (a
// positive integer) for diagnosis, e.g. to time every eligible plan and see whether a faster one sits past the cap.
int64_t convolutionAutotuneMaxCandidatePlans() {
    static const int64_t cap = [] {
        const char* value = std::getenv("THOR_CONVOLUTION_AUTOTUNE_MAX_CANDIDATES");
        if (value == nullptr || value[0] == '\0') {
            return kConvolutionAutotuneMaxCandidatePlans;
        }
        char* end = nullptr;
        const long long parsed = std::strtoll(value, &end, 10);
        if (end == value || *end != '\0' || parsed <= 0) {
            throw std::runtime_error("THOR_CONVOLUTION_AUTOTUNE_MAX_CANDIDATES must be a positive integer.");
        }
        return static_cast<int64_t>(parsed);
    }();
    return cap;
}
constexpr uint64_t kConvolutionAutotuneTargetRotationBytes = 512ULL * 1024ULL * 1024ULL;
constexpr uint64_t kConvolutionAutotuneMinFreeMemReserveBytes = 512ULL * 1024ULL * 1024ULL;
constexpr uint64_t kConvolutionAutotuneMaxFreeMemFractionDivisor = 4;
constexpr size_t kConvolutionSelectionCacheCapacity = 1024;

struct FrontendConvolutionAutotuneBinding {
    int64_t uid;
    // The operand the plan is built for: trial buffers and the cache key use its dims, the real-memory run its storage.
    ConvolutionOperand reference;
    bool rotate_for_timing = true;
};

struct FrontendConvolutionAutotuneCandidate {
    int64_t plan_index = -1;
    CudnnFrontendPlanSelection selection;
    bool failed = false;
    bool correctness_validated = false;
    float score_ms = std::numeric_limits<float>::infinity();
    std::string rejection_reason;
    std::vector<float> samples_ms;
    uint32_t launches_per_sample = 1;
};

struct FrontendConvolutionAutotuneTensorPool {
    std::vector<std::vector<Tensor>> rotating_tensors_by_binding;
    std::vector<std::unordered_map<int64_t, void*>> tensor_packs;
    // One workspace for every slot. Rotating operands keeps them cold; a stamped convolution's workspace is its
    // stream's shared scratch, reused by every launch on that stream, so the timing does not rotate it either.
    std::optional<Tensor> workspace;
};

static void selectFrontendConvolutionPlan(fe::graph::Graph& graph, const Stream& stream, int64_t plan_index, const char* op_name);

constexpr double kConvolutionValidationOutputSentinel = 1.0 / 512.0;

struct FrontendConvolutionCorrectnessValidation {
    int64_t lhs_uid = -1;
    int64_t rhs_uid = -1;
    int64_t output_uid = -1;
    ConvolutionKernelValidationSpec spec;
};

static CudnnFrontendPlanSelectionCache<std::string>& frontendConvolutionSelectionCache() {
    // C11: this is deliberately the only process-global convolution cache.  Its
    // value type is the immutable C2 recipe; live Frontend graphs and workspaces
    // remain owned by the individual stamped operation.
    static CudnnFrontendPlanSelectionCache<std::string> selections(kConvolutionSelectionCacheCapacity);
    return selections;
}

static void appendFrontendConvolutionCacheVector(std::ostringstream& out,
                                                  std::string_view name,
                                                  const std::vector<int64_t>& values) {
    out << name << '=';
    for (size_t i = 0; i < values.size(); ++i) {
        if (i != 0) {
            out << ',';
        }
        out << values[i];
    }
    out << ';';
}

static std::string frontendConvolutionSelectionCacheKey(
    const Stream& stream,
    ConvolutionKernelValidationKind kind,
    bool is_3d,
    uint64_t groups,
    DataType compute_dtype,
    const std::vector<int64_t>& strides,
    const std::vector<int64_t>& dilations,
    const std::vector<int64_t>& pre_padding,
    const std::vector<int64_t>& post_padding,
    const std::vector<FrontendConvolutionAutotuneBinding>& bindings) {
    std::ostringstream out;
    out << "cudnn_frontend_convolution:v1;gpu=" << stream.getGpuNum() << ";cudnn=" << static_cast<uint64_t>(cudnnGetVersion())
        << ";kind=" << static_cast<int>(kind) << ";rank=" << (is_3d ? 5 : 4) << ";groups=" << groups
        << ";compute=" << static_cast<int>(compute_dtype) << ';';
    appendFrontendConvolutionCacheVector(out, "stride", strides);
    appendFrontendConvolutionCacheVector(out, "dilation", dilations);
    appendFrontendConvolutionCacheVector(out, "pre", pre_padding);
    appendFrontendConvolutionCacheVector(out, "post", post_padding);

    std::vector<const FrontendConvolutionAutotuneBinding*> ordered_bindings;
    ordered_bindings.reserve(bindings.size());
    for (const FrontendConvolutionAutotuneBinding& binding : bindings) {
        ordered_bindings.push_back(&binding);
    }
    std::sort(ordered_bindings.begin(), ordered_bindings.end(), [](const auto* lhs, const auto* rhs) {
        return lhs->uid < rhs->uid;
    });
    for (const FrontendConvolutionAutotuneBinding* binding : ordered_bindings) {
        out << "uid=" << binding->uid << ":dtype=" << static_cast<int>(binding->reference.getDataType()) << ":dims=";
        const std::vector<uint64_t>& dims = binding->reference.dims;
        for (size_t i = 0; i < dims.size(); ++i) {
            if (i != 0) {
                out << ',';
            }
            out << dims[i];
        }
        out << ';';
    }
    return out.str();
}

static std::string frontendConvolutionCandidateIdentityString(const FrontendConvolutionAutotuneCandidate& candidate) {
    std::ostringstream out;
    out << "plan=" << candidate.plan_index << " engine=" << candidate.selection.engine_id << " knobs={";
    for (size_t i = 0; i < candidate.selection.knobs.size(); ++i) {
        if (i != 0) {
            out << ',';
        }
        out << candidate.selection.knobs[i].first << ':' << candidate.selection.knobs[i].second;
    }
    out << "} workspace=" << candidate.selection.expected_workspace_bytes;
    return out.str();
}

static bool sameFrontendConvolutionCandidateIdentity(const FrontendConvolutionAutotuneCandidate& lhs,
                                                     const FrontendConvolutionAutotuneCandidate& rhs) {
    return lhs.selection == rhs.selection;
}

struct FrontendConvolutionValidationBuffers {
    std::vector<Tensor> tensors;
    std::unordered_map<int64_t, size_t> tensor_index_by_uid;
    std::unordered_map<int64_t, uint64_t> input_seed_by_uid;
    std::unordered_map<int64_t, void*> tensor_pack;
};

static FrontendConvolutionValidationBuffers createFrontendConvolutionValidationBuffers(
    const std::vector<FrontendConvolutionAutotuneBinding>& bindings,
    const FrontendConvolutionCorrectnessValidation& validation,
    const Stream& stream) {
    FrontendConvolutionValidationBuffers buffers;
    buffers.tensors.reserve(bindings.size());
    buffers.tensor_index_by_uid.reserve(bindings.size());
    buffers.input_seed_by_uid.reserve(bindings.size());
    buffers.tensor_pack.reserve(bindings.size());

    bool saw_lhs = false;
    bool saw_rhs = false;
    bool saw_output = false;
    Stream fill_stream = stream;
    for (const FrontendConvolutionAutotuneBinding& binding : bindings) {
        const size_t tensor_index = buffers.tensors.size();
        buffers.tensors.emplace_back(binding.reference.getPlacement(), binding.reference.descriptor());
        Tensor& tensor = buffers.tensors.back();
        buffers.tensor_index_by_uid.emplace(binding.uid, tensor_index);
        buffers.tensor_pack.emplace(binding.uid, const_cast<void*>(static_cast<const void*>(tensor.getMemPtr<void>())));

        if (binding.uid == validation.output_uid) {
            // Do not initialize to zero: many legitimate convolution canary outputs
            // are zero because of padding or cancellation.  A non-lattice sentinel
            // makes an engine that silently leaves an output element unwritten fail
            // validation instead of accidentally matching the reference.
            tensor.fill(kConvolutionValidationOutputSentinel, fill_stream);
            saw_output = true;
        } else {
            const uint64_t seed = static_cast<uint64_t>(binding.uid);
            buffers.input_seed_by_uid.emplace(binding.uid, seed);
            fillConvolutionKernelValidationTensor(tensor, seed, fill_stream);
        }
        saw_lhs = saw_lhs || binding.uid == validation.lhs_uid;
        saw_rhs = saw_rhs || binding.uid == validation.rhs_uid;
    }

    if (!saw_lhs || !saw_rhs || !saw_output) {
        throw std::runtime_error("Internal cuDNN convolution correctness validation binding UID mismatch.");
    }
    fill_stream.synchronize();
    return buffers;
}

static Tensor& frontendConvolutionValidationTensor(FrontendConvolutionValidationBuffers& buffers, int64_t uid) {
    const auto it = buffers.tensor_index_by_uid.find(uid);
    if (it == buffers.tensor_index_by_uid.end()) {
        throw std::runtime_error("Internal cuDNN convolution correctness validation tensor UID was not allocated.");
    }
    return buffers.tensors.at(it->second);
}

static uint64_t frontendConvolutionValidationInputSeed(const FrontendConvolutionValidationBuffers& buffers, int64_t uid) {
    const auto it = buffers.input_seed_by_uid.find(uid);
    if (it == buffers.input_seed_by_uid.end()) {
        throw std::runtime_error("Internal cuDNN convolution correctness validation input seed UID was not allocated.");
    }
    return it->second;
}

static ConvolutionKernelValidationResult validateFrontendConvolutionCandidate(
    const CudnnFrontendExecutablePlan& candidate_plan,
    const Stream& stream,
    FrontendConvolutionValidationBuffers& buffers,
    const TensorPlacement& workspace_placement,
    const FrontendConvolutionCorrectnessValidation& validation,
    uint64_t workspace_bytes,
    const char* op_name) {

    Tensor& output = frontendConvolutionValidationTensor(buffers, validation.output_uid);
    Stream validation_stream = stream;

    // Every candidate starts from pristine validation operands. A rejected kernel
    // may itself have illegally overwritten an input; never let that corruption
    // poison the next-fastest candidate's correctness trial.
    for (const auto& [uid, seed] : buffers.input_seed_by_uid) {
        Tensor& input = frontendConvolutionValidationTensor(buffers, uid);
        fillConvolutionKernelValidationTensor(input, seed, validation_stream);
    }
    output.fill(kConvolutionValidationOutputSentinel, validation_stream);

    std::optional<Tensor> workspace;
    if (workspace_bytes > 0) {
        workspace.emplace(workspace_placement, TensorDescriptor(DataType::UINT8, {static_cast<uint64_t>(workspace_bytes)}));
        workspace->memsetAsync(validation_stream, 0);
    }
    void* workspace_ptr = workspace.has_value()
                              ? const_cast<void*>(static_cast<const void*>(workspace->getMemPtr<void>()))
                              : nullptr;

    try {
        candidate_plan.execute(stream.getCudnnHandle(), buffers.tensor_pack, workspace_ptr);
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("Failed to execute exact-replay cuDNN Frontend ") + op_name +
                                 " candidate during correctness validation: " + e.what());
    }

    Tensor& lhs = frontendConvolutionValidationTensor(buffers, validation.lhs_uid);
    Tensor& rhs = frontendConvolutionValidationTensor(buffers, validation.rhs_uid);

    const ConvolutionKernelValidationResult lhs_preserved = validateConvolutionKernelValidationInputUnchanged(
        lhs, frontendConvolutionValidationInputSeed(buffers, validation.lhs_uid), validation_stream);
    if (!lhs_preserved.passed) {
        throw std::runtime_error(std::string("cuDNN Frontend ") + op_name +
                                 " candidate modified validation lhs input: " +
                                 describeConvolutionKernelValidationFailure(lhs_preserved));
    }
    const ConvolutionKernelValidationResult rhs_preserved = validateConvolutionKernelValidationInputUnchanged(
        rhs, frontendConvolutionValidationInputSeed(buffers, validation.rhs_uid), validation_stream);
    if (!rhs_preserved.passed) {
        throw std::runtime_error(std::string("cuDNN Frontend ") + op_name +
                                 " candidate modified validation rhs input: " +
                                 describeConvolutionKernelValidationFailure(rhs_preserved));
    }

    return validateConvolutionKernelOutput(lhs, rhs, output, validation.spec, validation_stream);
}

static uint64_t safeAddAutotuneBytes(uint64_t a, uint64_t b) {
    if (b > std::numeric_limits<uint64_t>::max() - a) {
        return std::numeric_limits<uint64_t>::max();
    }
    return a + b;
}

static int chooseFrontendConvolutionAutotuneRotationSlots(const std::vector<FrontendConvolutionAutotuneBinding>& bindings,
                                                          const TensorPlacement& placement,
                                                          uint64_t workspace_bytes) {
    uint64_t rotating_slot_bytes = 0;
    for (const FrontendConvolutionAutotuneBinding& binding : bindings) {
        const uint64_t tensor_bytes = binding.reference.bytes();
        if (binding.rotate_for_timing) {
            rotating_slot_bytes = safeAddAutotuneBytes(rotating_slot_bytes, tensor_bytes);
        }
    }

    if (rotating_slot_bytes == 0) {
        return 1;
    }

    uint64_t available_for_autotune = 0;
    if (placement.getMemDevice() == TensorPlacement::MemDevices::GPU) {
        const uint64_t free_bytes = static_cast<uint64_t>(MachineEvaluator::instance().getFreeMemBytes(placement.getDeviceNum()));
        const uint64_t reserve_bytes = std::min(free_bytes, kConvolutionAutotuneMinFreeMemReserveBytes);
        const uint64_t after_reserve = free_bytes > reserve_bytes ? free_bytes - reserve_bytes : 0;
        available_for_autotune = after_reserve / kConvolutionAutotuneMaxFreeMemFractionDivisor;
        // The single shared workspace comes out of the same budget, once.
        available_for_autotune = available_for_autotune > workspace_bytes ? available_for_autotune - workspace_bytes : 0;
    } else {
        available_for_autotune = std::numeric_limits<uint64_t>::max();
    }

    const uint64_t max_affordable_slots = std::max<uint64_t>(1, available_for_autotune / rotating_slot_bytes);
    const uint64_t target_slots =
        std::max<uint64_t>(1, (kConvolutionAutotuneTargetRotationBytes + rotating_slot_bytes - 1) / rotating_slot_bytes);
    const uint64_t bounded_slots =
        std::min<uint64_t>(static_cast<uint64_t>(kConvolutionAutotuneMaxRotationSlots), std::min(target_slots, max_affordable_slots));
    return static_cast<int>(std::max<uint64_t>(1, bounded_slots));
}

static FrontendConvolutionAutotuneTensorPool createFrontendConvolutionAutotuneTensorPool(
    const std::vector<FrontendConvolutionAutotuneBinding>& bindings, const TensorPlacement& workspace_placement, uint64_t workspace_bytes) {
    FrontendConvolutionAutotuneTensorPool pool;
    const int rotation_slots = chooseFrontendConvolutionAutotuneRotationSlots(bindings, workspace_placement, workspace_bytes);

    pool.rotating_tensors_by_binding.resize(bindings.size());
    pool.tensor_packs.resize(rotation_slots);
    for (std::unordered_map<int64_t, void*>& tensor_pack : pool.tensor_packs) {
        tensor_pack.reserve(bindings.size());
    }

    for (size_t binding_index = 0; binding_index < bindings.size(); ++binding_index) {
        const FrontendConvolutionAutotuneBinding& binding = bindings[binding_index];
        if (binding.rotate_for_timing) {
            std::vector<Tensor>& rotating_tensors = pool.rotating_tensors_by_binding[binding_index];
            rotating_tensors.reserve(rotation_slots);
            for (int slot = 0; slot < rotation_slots; ++slot) {
                rotating_tensors.emplace_back(binding.reference.getPlacement(), binding.reference.descriptor());
                pool.tensor_packs[slot][binding.uid] =
                    const_cast<void*>(static_cast<const void*>(rotating_tensors.back().getMemPtr<void>()));
            }
        } else {
            void* ptr = binding.reference.address();
            for (std::unordered_map<int64_t, void*>& tensor_pack : pool.tensor_packs) {
                tensor_pack[binding.uid] = ptr;
            }
        }
    }

    if (workspace_bytes > 0) {
        pool.workspace.emplace(workspace_placement, TensorDescriptor(DataType::UINT8, {static_cast<uint64_t>(workspace_bytes)}), 256);
    }

    return pool;
}

static void touchFrontendConvolutionAutotuneTensorPool(FrontendConvolutionAutotuneTensorPool& pool, const Stream& stream) {
    Stream touch_stream = stream;
    for (std::vector<Tensor>& tensors : pool.rotating_tensors_by_binding) {
        for (Tensor& tensor : tensors) {
            tensor.memsetAsync(touch_stream, 0);
        }
    }
    if (pool.workspace.has_value()) {
        pool.workspace->memsetAsync(touch_stream, 0);
    }
    touch_stream.synchronize();
}

static void* frontendConvolutionAutotuneWorkspacePointer(FrontendConvolutionAutotuneTensorPool& pool) {
    if (!pool.workspace.has_value()) {
        return nullptr;
    }
    return const_cast<void*>(static_cast<const void*>(pool.workspace->getMemPtr<void>()));
}

static void selectFrontendConvolutionPlan(fe::graph::Graph& graph, const Stream& stream, int64_t plan_index, const char* op_name) {
    auto status = graph.build_plan_at_index(stream.getCudnnHandle(), plan_index);
    checkFrontendStatus(status, std::string("Failed to build cuDNN Frontend ") + op_name + " execution plan during autotune");
}

static void executeFrontendConvolutionPlanOnce(fe::graph::Graph& graph,
                                               const Stream& stream,
                                               FrontendConvolutionAutotuneTensorPool& pool,
                                               int iteration,
                                               const char* op_name) {
    if (pool.tensor_packs.empty()) {
        throw std::runtime_error(std::string(op_name) + " autotune tensor pack rotation pool is empty.");
    }

    std::unordered_map<int64_t, void*>& tensor_pack = pool.tensor_packs[static_cast<size_t>(iteration) % pool.tensor_packs.size()];
    void* workspace_ptr = frontendConvolutionAutotuneWorkspacePointer(pool);
    auto status = graph.execute(stream.getCudnnHandle(), tensor_pack, workspace_ptr);
    if (!status.is_good()) {
        throw std::runtime_error(std::string("Failed to execute cuDNN Frontend ") + op_name +
                                 " plan during autotune: " + status.get_message());
    }
}

// Contest timing, as in the cuBLASLt contest (CublasMatrixMultiply.cpp, runGemmContestRounds).
//
// A sample is one event pair around launches_per_sample back-to-back executions of one plan, each on the next rotation
// slot, and its time is the pair's elapsed time over the executions. Before the executions a hold kernel keeps the GPU
// busy while the host queues them, so the GPU reaches them with all of them queued and runs them back to back. The hold
// is sized from the host's time per execution in the previous sample; a sample whose queueing outlasted its hold is
// queued once more with the longer hold before it counts. The graph has one selected plan at a time, so every sample
// ends with a synchronize before the next candidate's plan is selected (as before).
//
// Timing each execution with its own new pair of events and a synchronize, as the contest used to, measured the host
// for small convolutions: the start event fires as soon as it is recorded on an idle GPU, and the sample then includes
// the host's time to launch the plan (cuDNN Frontend's execute) as well as the kernels.
constexpr double kConvolutionAutotuneSampleTargetMicroseconds = 20.0;
constexpr uint32_t kConvolutionAutotuneMaxLaunchesPerSample = 8;
constexpr double kConvolutionAutotuneMaxHoldMicroseconds = 20000.0;
// The host's time to queue one execution, assumed until a sample has measured it.
constexpr double kConvolutionAutotuneFirstQueueMicrosecondsPerLaunch = 50.0;

struct FrontendConvolutionAutotuneTimer {
    explicit FrontendConvolutionAutotuneTimer(int gpu_num)
        : start(gpu_num, /*enableTiming=*/true), stop(gpu_num, /*enableTiming=*/true, /*expectingHostToWaitOnThisOne=*/true) {}

    Event start;
    Event stop;
    double queue_microseconds_per_launch = kConvolutionAutotuneFirstQueueMicrosecondsPerLaunch;
};

// Milliseconds per execution of the graph's selected plan.
static float timeFrontendConvolutionPlanSample(fe::graph::Graph& graph,
                                               const Stream& stream,
                                               FrontendConvolutionAutotuneTensorPool& pool,
                                               FrontendConvolutionAutotuneTimer& timer,
                                               int& iteration,
                                               uint32_t launches,
                                               const char* op_name) {
    launches = std::max(launches, 1u);
    float milliseconds = std::numeric_limits<float>::infinity();
    for (int attempt = 0; attempt < 2; ++attempt) {
        const double hold_microseconds = std::clamp(1.5 * timer.queue_microseconds_per_launch * static_cast<double>(launches) + 20.0,
                                                    20.0,
                                                    kConvolutionAutotuneMaxHoldMicroseconds);
        holdStreamForTimingContest(stream, static_cast<uint32_t>(hold_microseconds));
        const auto queue_start = std::chrono::steady_clock::now();
        timer.start.record(stream);
        for (uint32_t i = 0; i < launches; ++i) {
            executeFrontendConvolutionPlanOnce(graph, stream, pool, iteration++, op_name);
        }
        timer.stop.record(stream);
        const double queue_microseconds =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - queue_start).count();
        timer.queue_microseconds_per_launch = queue_microseconds / static_cast<double>(launches);
        milliseconds = timer.stop.synchronizeAndReportElapsedTimeInMilliseconds(timer.start) / static_cast<float>(launches);
        if (queue_microseconds <= hold_microseconds) {
            break;
        }
    }
    return milliseconds;
}

static uint32_t frontendConvolutionAutotuneLaunchesPerSample(float launch_milliseconds) {
    if (!(launch_milliseconds > 0.0f) || !std::isfinite(launch_milliseconds)) {
        return 1;
    }
    const double launches = std::ceil(kConvolutionAutotuneSampleTargetMicroseconds / (1000.0 * static_cast<double>(launch_milliseconds)));
    return static_cast<uint32_t>(std::clamp(launches, 1.0, static_cast<double>(kConvolutionAutotuneMaxLaunchesPerSample)));
}

static float scoreFrontendConvolutionAutotuneSamples(const std::vector<float>& samples_ms) {
    if (samples_ms.empty()) {
        return std::numeric_limits<float>::infinity();
    }
    std::vector<float> sorted = samples_ms;
    std::sort(sorted.begin(), sorted.end());
    const size_t drop_each_side = sorted.size() >= 5 ? 1 : 0;
    const size_t begin = drop_each_side;
    const size_t end = sorted.size() - drop_each_side;
    double total_ms = 0.0;
    size_t count = 0;
    for (size_t i = begin; i < end; ++i) {
        if (!std::isfinite(sorted[i])) {
            continue;
        }
        total_ms += static_cast<double>(sorted[i]);
        ++count;
    }
    if (count == 0) {
        return std::numeric_limits<float>::infinity();
    }
    return static_cast<float>(total_ms / static_cast<double>(count));
}

}  // namespace

void clearCudnnFrontendConvolutionSelectionCacheForTests() { frontendConvolutionSelectionCache().clear(); }

size_t cachedCudnnFrontendConvolutionSelectionCountForTests() { return frontendConvolutionSelectionCache().size(); }

uint64_t cudnnFrontendConvolutionSelectionCacheHitCountForTests() { return frontendConvolutionSelectionCache().hitCount(); }

uint64_t cudnnFrontendConvolutionSelectionCacheMissCountForTests() { return frontendConvolutionSelectionCache().missCount(); }

static CudnnFrontendPlanSelection autotuneFrontendConvolutionSelection(
    const Stream& stream,
    const std::vector<FrontendConvolutionAutotuneBinding>& autotune_bindings,
    const TensorPlacement& workspace_placement,
    const char* op_name,
    const std::function<std::shared_ptr<fe::graph::Graph>()>& graph_factory,
    DataType compute_dtype,
    DataType lhs_dtype,
    DataType rhs_dtype,
    const FrontendConvolutionCorrectnessValidation& correctness_validation,
    uint64_t workspace_limit_bytes) {
    if (!graph_factory) {
        throw std::runtime_error(std::string("cuDNN Frontend ") + op_name + " autotune requires a graph factory.");
    }

    std::shared_ptr<fe::graph::Graph> autotune_graph = graph_factory();
    if (!autotune_graph || autotune_graph.use_count() != 1) {
        throw std::runtime_error(std::string("cuDNN Frontend ") + op_name +
                                 " autotune requires a pristine operation-local scratch graph.");
    }
    buildFrontendConvolutionCandidatePlans(
        *autotune_graph, stream, op_name, compute_dtype, lhs_dtype, rhs_dtype);

    const int64_t plan_count = autotune_graph->get_execution_plan_count();
    if (plan_count <= 0) {
        throw std::runtime_error(std::string("cuDNN Frontend ") + op_name + " produced no execution plans.");
    }

    // cuDNN Frontend returns execution plans in heuristic-ranked order for the requested modes.
    // Autotune only the front of that ordered pool so placement does not devolve into measuring
    // every possible engine/configuration. If this pool cannot produce a runnable plan, fail loudly.
    const int64_t candidate_limit = std::min(plan_count, convolutionAutotuneMaxCandidatePlans());

    std::vector<FrontendConvolutionAutotuneCandidate> candidates;
    candidates.reserve(static_cast<size_t>(candidate_limit));
    uint64_t max_workspace_bytes = 0;
    // Plans whose workspace is over the limit are not timed (ConvolutionWorkspacePolicy.h). If every plan is, the one
    // with the smallest workspace is timed alone, so there is still a plan.
    size_t over_limit_count = 0;
    std::optional<FrontendConvolutionAutotuneCandidate> smallest_over_limit;

    // Numerical-note and support filtering may bar some of the highest-ranked raw
    // plan indices. Scan the heuristic list until we have the desired number of
    // buildable eligible candidates rather than letting barred plans consume the cap.
    for (int64_t plan_index = 0; plan_index < plan_count &&
                                 static_cast<int64_t>(candidates.size()) < candidate_limit;
         ++plan_index) {
        auto status = autotune_graph->build_plan_at_index(stream.getCudnnHandle(), plan_index);
        if (!status.is_good()) {
            continue;
        }

        FrontendConvolutionAutotuneCandidate candidate;
        candidate.plan_index = plan_index;
        try {
            candidate.selection = cudnnFrontendPlanSelectionAtIndex(*autotune_graph, plan_index, op_name);
        } catch (const std::exception&) {
            // A candidate that cannot expose a stable structured identity cannot be
            // replayed safely on an operation-local production graph. Do not autotune it.
            continue;
        }
        bool duplicate_identity = false;
        for (const FrontendConvolutionAutotuneCandidate& existing : candidates) {
            if (sameFrontendConvolutionCandidateIdentity(existing, candidate)) {
                duplicate_identity = true;
                break;
            }
        }
        if (duplicate_identity) {
            continue;
        }
        candidate.samples_ms.reserve(kConvolutionAutotuneTimedIterations);
        if (candidate.selection.expected_workspace_bytes > workspace_limit_bytes) {
            ++over_limit_count;
            if (!smallest_over_limit.has_value() ||
                candidate.selection.expected_workspace_bytes < smallest_over_limit->selection.expected_workspace_bytes) {
                smallest_over_limit = candidate;
            }
            continue;
        }
        max_workspace_bytes = std::max(max_workspace_bytes, candidate.selection.expected_workspace_bytes);
        candidates.push_back(std::move(candidate));
    }

    if (candidates.empty() && smallest_over_limit.has_value()) {
        max_workspace_bytes = smallest_over_limit->selection.expected_workspace_bytes;
        candidates.push_back(std::move(smallest_over_limit.value()));
        if (thorConvolutionDiagnosticsEnabled()) {
            std::fprintf(stderr,
                         "[thor convolution] %s every plan's workspace is over the %llu-byte limit; timing only the "
                         "smallest, %s\n",
                         op_name,
                         static_cast<unsigned long long>(workspace_limit_bytes),
                         frontendConvolutionCandidateIdentityString(candidates.back()).c_str());
            std::fflush(stderr);
        }
    }

    if (candidates.empty()) {
        throw std::runtime_error(std::string("cuDNN Frontend ") + op_name +
                                 " autotune could not build any eligible heuristic-ranked execution plan.");
    }

    auto mark_candidate_failed = [&](FrontendConvolutionAutotuneCandidate& candidate, std::string reason = {}) {
        candidate.failed = true;
        candidate.correctness_validated = false;
        candidate.score_ms = std::numeric_limits<float>::infinity();
        candidate.rejection_reason = std::move(reason);
        candidate.samples_ms.clear();
        Stream recovery_stream = stream;
        try {
            recovery_stream.synchronize();
        } catch (const std::exception&) {
            // If the failed cuDNN plan left an asynchronous runtime error behind, the next concrete execution
            // will report it. Do not let one autotune candidate select a bad plan for this convolution.
        }
    };

    if (thorConvolutionDiagnosticsVerbose()) {
        std::fprintf(stderr,
                     "[thor convolution] %s stream=%llu cudnn=%zu plans=%lld candidates=%zu (cap %lld) "
                     "workspace_limit=%llu over_limit=%zu\n",
                     op_name,
                     static_cast<unsigned long long>(stream.getId()),
                     static_cast<size_t>(cudnnGetVersion()),
                     static_cast<long long>(plan_count),
                     candidates.size(),
                     static_cast<long long>(convolutionAutotuneMaxCandidatePlans()),
                     static_cast<unsigned long long>(workspace_limit_bytes),
                     over_limit_count);
        for (const FrontendConvolutionAutotuneCandidate& candidate : candidates) {
            std::fprintf(stderr, "[thor convolution]   candidate %s\n", frontendConvolutionCandidateIdentityString(candidate).c_str());
        }
        std::fflush(stderr);
    }

    // First rank the runnable candidates strictly by measured performance.  Correctness
    // validation is intentionally *not* paid for every candidate: Thor validates the
    // fastest remaining candidate, rejects it permanently for this placement if it is
    // numerically wrong, then walks down the measured ranking until one proves correct.
    // This preserves normal autotune cost while making correctness a hard eligibility
    // requirement for the production plan.
    {
        FrontendConvolutionAutotuneTensorPool timing_pool =
            createFrontendConvolutionAutotuneTensorPool(autotune_bindings, workspace_placement, max_workspace_bytes);
        touchFrontendConvolutionAutotuneTensorPool(timing_pool, stream);

        int iteration = 0;
        for (int warmup = 0; warmup < kConvolutionAutotuneWarmupIterations; ++warmup) {
            for (size_t offset = 0; offset < candidates.size(); ++offset) {
                const size_t candidate_index = (offset + static_cast<size_t>(warmup)) % candidates.size();
                FrontendConvolutionAutotuneCandidate& candidate = candidates[candidate_index];
                if (candidate.failed) {
                    continue;
                }

                try {
                    selectFrontendConvolutionPlan(*autotune_graph, stream, candidate.plan_index, op_name);
                    executeFrontendConvolutionPlanOnce(*autotune_graph, stream, timing_pool, iteration++, op_name);
                    // build_plan_at_index() mutates the graph's selected execution plan. Do not
                    // switch that plan while a previously selected plan can still be executing
                    // asynchronously on this same graph. Timed iterations synchronize through
                    // their stop event; warm-up iterations need the equivalent barrier here.
                    Stream warmup_stream = stream;
                    warmup_stream.synchronize();
                } catch (const std::exception& e) {
                    mark_candidate_failed(candidate, std::string("warmup execution failed: ") + e.what());
                }
            }
        }

        Stream timing_stream = stream;
        timing_stream.synchronize();

        // Each candidate's launches per sample, from one untimed two-execution sample: about
        // kConvolutionAutotuneSampleTargetMicroseconds of GPU time a sample.
        FrontendConvolutionAutotuneTimer timer(stream.getGpuNum());
        for (FrontendConvolutionAutotuneCandidate& candidate : candidates) {
            if (candidate.failed) {
                continue;
            }
            try {
                selectFrontendConvolutionPlan(*autotune_graph, stream, candidate.plan_index, op_name);
                const float launch_milliseconds =
                    timeFrontendConvolutionPlanSample(*autotune_graph, stream, timing_pool, timer, iteration, 2, op_name);
                candidate.launches_per_sample = frontendConvolutionAutotuneLaunchesPerSample(launch_milliseconds);
            } catch (const std::exception& e) {
                mark_candidate_failed(candidate, std::string("calibration execution failed: ") + e.what());
            }
        }

        for (int timed_round = 0; timed_round < kConvolutionAutotuneTimedIterations; ++timed_round) {
            for (size_t offset = 0; offset < candidates.size(); ++offset) {
                const size_t candidate_index = (offset + static_cast<size_t>(timed_round)) % candidates.size();
                FrontendConvolutionAutotuneCandidate& candidate = candidates[candidate_index];
                if (candidate.failed) {
                    continue;
                }

                try {
                    selectFrontendConvolutionPlan(*autotune_graph, stream, candidate.plan_index, op_name);
                    const float milliseconds = timeFrontendConvolutionPlanSample(
                        *autotune_graph, stream, timing_pool, timer, iteration, candidate.launches_per_sample, op_name);
                    if (std::isfinite(milliseconds)) {
                        candidate.samples_ms.push_back(milliseconds);
                    } else {
                        mark_candidate_failed(candidate, "timing produced a non-finite latency");
                    }
                } catch (const std::exception& e) {
                    mark_candidate_failed(candidate, std::string("timed execution failed: ") + e.what());
                }
            }
        }

        for (FrontendConvolutionAutotuneCandidate& candidate : candidates) {
            if (!candidate.failed && !candidate.samples_ms.empty()) {
                candidate.score_ms = scoreFrontendConvolutionAutotuneSamples(candidate.samples_ms);
            }
        }
    }

    // The timing pool can be hundreds of MiB.  It is intentionally out of scope before
    // correctness validation allocates exact-geometry non-zero tensors.
    Stream post_timing_stream = stream;
    post_timing_stream.synchronize();

    size_t timed_candidate_count = 0;
    for (const FrontendConvolutionAutotuneCandidate& candidate : candidates) {
        if (!candidate.failed && std::isfinite(candidate.score_ms)) {
            ++timed_candidate_count;
        }
    }
    if (timed_candidate_count == 0) {
        std::ostringstream message;
        message << "cuDNN Frontend " << op_name << " autotune could not time any runnable candidate.";
        for (const FrontendConvolutionAutotuneCandidate& candidate : candidates) {
            if (!candidate.rejection_reason.empty()) {
                message << " [" << frontendConvolutionCandidateIdentityString(candidate) << " => "
                        << candidate.rejection_reason << ']';
            }
        }
        throw std::runtime_error(message.str());
    }

    if (thorConvolutionDiagnosticsVerbose()) {
        for (const FrontendConvolutionAutotuneCandidate& candidate : candidates) {
            if (!candidate.failed && std::isfinite(candidate.score_ms)) {
                std::fprintf(stderr,
                             "[thor convolution] %s timed candidate %s score_ms=%.9g\n",
                             op_name,
                             frontendConvolutionCandidateIdentityString(candidate).c_str(),
                             static_cast<double>(candidate.score_ms));
            }
        }
        std::fflush(stderr);
    }

    FrontendConvolutionValidationBuffers validation_buffers =
        createFrontendConvolutionValidationBuffers(autotune_bindings, correctness_validation, stream);

    FrontendConvolutionAutotuneCandidate* best_candidate = nullptr;
    float best_score_ms = std::numeric_limits<float>::infinity();
    std::optional<CudnnFrontendExecutablePlan> selected_plan;
    std::vector<std::string> correctness_rejections;

    while (true) {
        // The fastest remaining candidate, or a near-tie with a much smaller workspace (ConvolutionWorkspacePolicy.h).
        std::vector<ConvolutionContestScore> contestants;
        contestants.reserve(candidates.size());
        for (const FrontendConvolutionAutotuneCandidate& candidate : candidates) {
            const bool eligible = !candidate.failed && !candidate.correctness_validated && std::isfinite(candidate.score_ms);
            contestants.push_back(ConvolutionContestScore{
                .score_ms = eligible ? candidate.score_ms : std::numeric_limits<float>::infinity(),
                .workspace_bytes = candidate.selection.expected_workspace_bytes,
                .plan_index = candidate.plan_index,
            });
        }
        const std::optional<size_t> chosen = chooseConvolutionContestant(contestants);
        if (!chosen.has_value()) {
            break;
        }
        FrontendConvolutionAutotuneCandidate* candidate_to_validate = &candidates[chosen.value()];

        try {
            // Recreate the exact structured winner through the common cuDNN Frontend
            // recipe replay path. This move-only executable exists only long enough
            // to prove the recipe correct; C11 publishes the immutable recipe and
            // production subsequently replays a fresh stamp-local executable from it.
            ScopedGpu candidate_graph_gpu(stream.getGpuNum());
            CudnnFrontendExecutablePlan candidate_plan = replayCudnnFrontendExecutablePlan(
                graph_factory, candidate_to_validate->selection, stream.getCudnnHandle(), op_name);

            const uint64_t candidate_workspace_bytes = candidate_plan.workspaceBytes();
            const ConvolutionKernelValidationResult validation_result = validateFrontendConvolutionCandidate(candidate_plan,
                                                                                                               stream,
                                                                                                               validation_buffers,
                                                                                                               workspace_placement,
                                                                                                               correctness_validation,
                                                                                                               candidate_workspace_bytes,
                                                                                                               op_name);
            if (!validation_result.passed) {
                const std::string reason = describeConvolutionKernelValidationFailure(validation_result);
                correctness_rejections.push_back(frontendConvolutionCandidateIdentityString(*candidate_to_validate) + " => " + reason);
                if (thorConvolutionDiagnosticsEnabled()) {
                    std::fprintf(stderr,
                                 "[thor convolution] %s correctness rejected %s: %s\n",
                                 op_name,
                                 frontendConvolutionCandidateIdentityString(*candidate_to_validate).c_str(),
                                 reason.c_str());
                    std::fflush(stderr);
                }
                mark_candidate_failed(*candidate_to_validate, std::string("independent reference mismatch: ") + reason);
                continue;
            }

            candidate_to_validate->correctness_validated = true;
            best_candidate = candidate_to_validate;
            best_score_ms = candidate_to_validate->score_ms;
            selected_plan.emplace(std::move(candidate_plan));
            if (thorConvolutionDiagnosticsEnabled()) {
                std::fprintf(stderr,
                             "[thor convolution] %s correctness validated %s checked_elements=%llu max_abs_error=%.9g\n",
                             op_name,
                             frontendConvolutionCandidateIdentityString(*candidate_to_validate).c_str(),
                             static_cast<unsigned long long>(validation_result.checked_elements),
                             static_cast<double>(validation_result.max_abs_error));
                std::fflush(stderr);
            }
            break;
        } catch (const std::exception& e) {
            const std::string reason = std::string("exact-replay/correctness validation failed: ") + e.what();
            correctness_rejections.push_back(frontendConvolutionCandidateIdentityString(*candidate_to_validate) + " => " + reason);
            if (thorConvolutionDiagnosticsEnabled()) {
                std::fprintf(stderr,
                             "[thor convolution] %s correctness rejected %s: %s\n",
                             op_name,
                             frontendConvolutionCandidateIdentityString(*candidate_to_validate).c_str(),
                             reason.c_str());
                std::fflush(stderr);
            }
            mark_candidate_failed(*candidate_to_validate, reason);
        }
    }

    if (best_candidate == nullptr) {
        std::ostringstream message;
        message << "cuDNN Frontend " << op_name
                << " autotune found no candidate that passed Thor's independent full-output correctness validation.";
        if (!correctness_rejections.empty()) {
            message << " Rejections:";
            for (const std::string& rejection : correctness_rejections) {
                message << " [" << rejection << ']';
            }
        }
        throw std::runtime_error(message.str());
    }

    if (!selected_plan.has_value() || !best_candidate->correctness_validated) {
        throw std::runtime_error(std::string("cuDNN Frontend ") + op_name +
                                 " lost the independently validated exact execution plan before placement completed.");
    }
    if (selected_plan->selection() != best_candidate->selection ||
        selected_plan->workspaceBytes() != best_candidate->selection.expected_workspace_bytes) {
        throw std::runtime_error(std::string("cuDNN Frontend ") + op_name +
                                 " validated exact plan no longer matches its timed selection recipe.");
    }

    if (thorConvolutionDiagnosticsEnabled()) {
        // The fastest timed score, rejected or not, shows what a smaller workspace cost.
        float fastest_score_ms = std::numeric_limits<float>::infinity();
        for (const FrontendConvolutionAutotuneCandidate& candidate : candidates) {
            if (std::isfinite(candidate.score_ms)) {
                fastest_score_ms = std::min(fastest_score_ms, candidate.score_ms);
            }
        }
        std::fprintf(stderr,
                     "[thor convolution] %s selected %s score_ms=%.9g fastest_ms=%.9g workspace_limit=%llu "
                     "validation_plan=%lld validated=1 stream=%llu\n",
                     op_name,
                     frontendConvolutionCandidateIdentityString(*best_candidate).c_str(),
                     static_cast<double>(best_score_ms),
                     static_cast<double>(fastest_score_ms),
                     static_cast<unsigned long long>(workspace_limit_bytes),
                     static_cast<long long>(selected_plan->planIndex()),
                     static_cast<unsigned long long>(stream.getId()));
        std::fflush(stderr);
    }

    // This is the C11 publication boundary.  Nothing leaves selection until an
    // exact replay of this recipe has passed Thor's independent mathematical
    // reference.  The caller may therefore publish only this immutable value to
    // the process-global cache; the validated executable itself remains local
    // scratch state and is destroyed on return.
    return selected_plan->selection();
}

static void prepareFrontendConvolutionExecutable(
    BuiltConvolution& built,
    const Stream& stream,
    const std::string& base_selection_cache_key,
    const std::vector<FrontendConvolutionAutotuneBinding>& autotune_bindings,
    const TensorPlacement& workspace_placement,
    const char* op_name,
    const CudnnFrontendGraphFactory& graph_factory,
    DataType compute_dtype,
    DataType lhs_dtype,
    DataType rhs_dtype,
    const FrontendConvolutionCorrectnessValidation& correctness_validation) {
    ScopedGpu scoped_gpu(stream.getGpuNum());

    // The workspace limit depends on free memory, so it is part of the key: a choice made with room to spare is not
    // reused once memory is scarce. It is a power of two, so it changes only when free memory halves.
    const uint64_t workspace_limit_bytes = convolutionWorkspaceLimitBytes(
        static_cast<uint64_t>(MachineEvaluator::instance().getFreeMemBytes(stream.getGpuNum())));
    const std::string selection_cache_key =
        base_selection_cache_key + "workspace_limit=" + std::to_string(workspace_limit_bytes) + ';';

    // The selector is the only path that can publish a new recipe.  It returns
    // only after exact replay plus Thor's independent full-output oracle has
    // accepted the candidate, so a cache hit carries the same correctness
    // qualification as the miss that originally populated it.
    const CudnnFrontendPlanSelection selection = frontendConvolutionSelectionCache().getOrSelect(selection_cache_key, [&]() {
        return autotuneFrontendConvolutionSelection(stream,
                                                    autotune_bindings,
                                                    workspace_placement,
                                                    op_name,
                                                    graph_factory,
                                                    compute_dtype,
                                                    lhs_dtype,
                                                    rhs_dtype,
                                                    correctness_validation,
                                                    workspace_limit_bytes);
    });

    // Cache values are recipes, never executables.  Every stamp replays its own
    // fresh graph/plan even on a cache hit so descriptors, handles and workspace
    // ownership cannot cross execution domains.
    CudnnFrontendExecutablePlan executable =
        replayCudnnFrontendExecutablePlan(graph_factory, selection, stream.getCudnnHandle(), op_name);
    if (executable.selection() != selection || executable.workspaceBytes() != selection.expected_workspace_bytes) {
        throw std::runtime_error(std::string("cuDNN Frontend ") + op_name +
                                 " local replay diverged from its correctness-validated cached selection recipe.");
    }
    if (executable.workspaceBytes() > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        throw std::runtime_error(std::string("cuDNN Frontend ") + op_name + " workspace does not fit size_t.");
    }

    built.workspace_bytes = static_cast<size_t>(executable.workspaceBytes());
    built.frontend_plan.emplace(std::move(executable));
    built.correctness_validated = true;
}

static void executeFrontendConvolutionGraph(const BuiltConvolution& built,
                                            const Stream& run_stream,
                                            std::unordered_map<int64_t, void*>& tensor_pack,
                                            const StageScratch& workspace,
                                            const char* op_name) {
    if (!built.frontend_plan.has_value()) {
        throw std::runtime_error(std::string(op_name) + " missing operation-local cuDNN Frontend executable plan.");
    }
    if (!built.correctness_validated) {
        throw std::runtime_error(std::string(op_name) +
                                 " has no independently correctness-validated cuDNN Frontend execution plan.");
    }
    if (built.workspace_bytes != built.frontend_plan->workspaceBytes()) {
        throw std::runtime_error(std::string(op_name) + " cuDNN Frontend workspace metadata diverged from its executable plan.");
    }

    void* workspace_ptr = nullptr;
    if (built.workspace_bytes > 0) {
        if (workspace.empty()) {
            throw std::runtime_error(std::string(op_name) + " requires cuDNN Frontend workspace, but none was allocated.");
        }
        if (workspace.bytes() < built.workspace_bytes) {
            throw std::runtime_error(std::string(op_name) + " received undersized cuDNN Frontend workspace.");
        }
        // Leased stream scratch can move between stampings, so read it at every launch.
        workspace_ptr = workspace.pointerFor(run_stream, op_name);
    }

    cudnnHandle_t handle = run_stream.getCudnnHandle();
    if (thorConvolutionDiagnosticsEnabled()) {
        cudaStream_t handle_stream = nullptr;
        const cudnnStatus_t stream_status = cudnnGetStream(handle, &handle_stream);
        if (stream_status != CUDNN_STATUS_SUCCESS) {
            throw std::runtime_error(std::string(op_name) + " failed to query its cuDNN handle stream: " +
                                     cudnnGetErrorString(stream_status));
        }
        if (handle_stream != run_stream.getStream()) {
            std::ostringstream message;
            message << op_name << " cuDNN handle/stream invariant is broken: Thor Stream id=" << run_stream.getId()
                    << " owns cudaStream=" << static_cast<const void*>(run_stream.getStream())
                    << " but cudnnGetStream(handle) returned " << static_cast<const void*>(handle_stream) << '.';
            throw std::runtime_error(message.str());
        }
        if (thorConvolutionDiagnosticsTrace()) {
            const CudnnFrontendPlanSelection& selection = built.frontend_plan->selection();
            std::ostringstream knobs;
            knobs << '{';
            for (size_t i = 0; i < selection.knobs.size(); ++i) {
                if (i != 0) {
                    knobs << ',';
                }
                knobs << selection.knobs[i].first << ':' << selection.knobs[i].second;
            }
            knobs << '}';
            std::fprintf(stderr,
                         "[thor convolution] execute %s stream=%llu cuda_stream=%p cudnn_handle=%p engine=%lld knobs=%s "
                         "plan=%lld executable=%llu workspace=%zu scratch=%s\n",
                         op_name,
                         static_cast<unsigned long long>(run_stream.getId()),
                         static_cast<void*>(run_stream.getStream()),
                         static_cast<void*>(handle),
                         static_cast<long long>(selection.engine_id),
                         knobs.str().c_str(),
                         static_cast<long long>(built.frontend_plan->planIndex()),
                         static_cast<unsigned long long>(built.frontend_plan->executableId()),
                         built.workspace_bytes,
                         workspace.empty() ? "none" : (workspace.isLeased() ? "stream" : "private"));
            std::fflush(stderr);
        }
    }

    try {
        built.frontend_plan->execute(handle, tensor_pack, workspace_ptr);
    } catch (const std::exception& e) {
        throw std::runtime_error(std::string("Failed to execute autotuned cuDNN Frontend ") + op_name + " graph: " + e.what());
    }
}

static CublasMatrixMultiply::EpilogueFusion toCublasEpilogueFusion(MatmulEpilogue epilogue) {
    switch (epilogue) {
        case MatmulEpilogue::Default:
            return CublasMatrixMultiply::EpilogueFusion::Default;
        case MatmulEpilogue::Relu:
            return CublasMatrixMultiply::EpilogueFusion::Relu;
        case MatmulEpilogue::Gelu:
            return CublasMatrixMultiply::EpilogueFusion::Gelu;
    }
    throw std::runtime_error("Unknown MatmulEpilogue value.");
}

static CublasMatrixMultiply::BackwardEpilogueFusion toCublasBackwardEpilogueFusion(MatmulBackwardEpilogue epilogue) {
    switch (epilogue) {
        case MatmulBackwardEpilogue::DRelu:
            return CublasMatrixMultiply::BackwardEpilogueFusion::DRelu;
        case MatmulBackwardEpilogue::DGelu:
            return CublasMatrixMultiply::BackwardEpilogueFusion::DGelu;
        case MatmulBackwardEpilogue::Default:
            break;
    }
    throw std::runtime_error("Default or unknown MatmulBackwardEpilogue cannot be lowered to a cuBLASLt backward epilogue.");
}

static int32_t leadingDimensionForStoredMatrix(const Tensor& matrix) {
    const std::vector<uint64_t> dims = matrix.getDimensions();
    if (dims.size() != 2) {
        throw std::runtime_error("GEMM/epilogue workspace planning currently only supports rank-2 tensors.");
    }
    return static_cast<int32_t>(dims[1]);
}

static int32_t checkedMatmulInt32(uint64_t value, const char* role) {
    if (value > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        throw std::runtime_error(std::string("Expression matmul ") + role + " exceeds the cuBLASLt int32 limit.");
    }
    return static_cast<int32_t>(value);
}

static int64_t checkedMatmulInt64(uint64_t value, const char* role) {
    if (value > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        throw std::runtime_error(std::string("Expression matmul ") + role + " exceeds the cuBLASLt int64 stride limit.");
    }
    return static_cast<int64_t>(value);
}

static BucketedCublasGemmRowBinding toBucketedRowBinding(MatmulPackedRowBinding binding) {
    switch (binding) {
        case MatmulPackedRowBinding::RowsA: return BucketedCublasGemmRowBinding::RowsA;
        case MatmulPackedRowBinding::RowsB: return BucketedCublasGemmRowBinding::RowsB;
        case MatmulPackedRowBinding::RowsAAndRowsB: return BucketedCublasGemmRowBinding::RowsAAndRowsB;
        case MatmulPackedRowBinding::None: break;
    }
    throw std::invalid_argument("Expression packed-row matmul requires a non-empty row binding.");
}

std::unique_ptr<BuiltMatmul> StampedEquation::buildMatmul(const std::shared_ptr<CompiledMatmul>& compiled_matmul,
                                                          const StridedSpan& lhs,
                                                          const StridedSpan& rhs,
                                                          const std::optional<Tensor>& addend,
                                                          const Tensor& output,
                                                          int device_num,
                                                          const std::optional<Tensor>& epilogue_aux,
                                                          const std::optional<Tensor>& bgrad_output,
                                                          const std::optional<MatmulOperands>& group) {
    if (!compiled_matmul) {
        throw std::runtime_error("buildMatmul requires non-null compiled payload.");
    }

    const bool plain_matmul = compiled_matmul->op == ExprOp::MATMUL && compiled_matmul->epilogue == MatmulEpilogue::Default &&
                              compiled_matmul->backward_epilogue == MatmulBackwardEpilogue::Default &&
                              !compiled_matmul->bgrad_output_dtype.has_value();
    const bool bucketed_packed_rows = compiled_matmul->packed_row_binding != MatmulPackedRowBinding::None;
    if (bucketed_packed_rows && (!plain_matmul || compiled_matmul->packed_row_capacity == 0)) {
        throw std::runtime_error("Packed-row bucketed expression matmul currently requires a plain MATMUL with non-zero capacity.");
    }
    if (group.has_value() && (!plain_matmul || bucketed_packed_rows || addend.has_value())) {
        throw std::runtime_error("buildMatmul received a grouped MATMUL group for a stage that is not a plain, unpacked MATMUL.");
    }
    if (plain_matmul) {
        if (lhs.getDimensions().size() < 2 || rhs.getDimensions().size() < 2 || output.getDimensions().size() < 2) {
            throw std::runtime_error("buildMatmul requires rank >= 2 tensors for MATMUL.");
        }
    } else if (lhs.getDimensions().size() != 2 || rhs.getDimensions().size() != 2 || output.getDimensions().size() != 2) {
        throw std::runtime_error("GEMM and fused MATMUL epilogues currently require rank-2 tensors.");
    }

    if (compiled_matmul->backward_epilogue != MatmulBackwardEpilogue::Default && !epilogue_aux.has_value()) {
        throw std::runtime_error("buildMatmul backward cuBLASLt epilogue requires epilogue_aux.");
    }
    if (compiled_matmul->bgrad_output_dtype.has_value() && !bgrad_output.has_value()) {
        throw std::runtime_error("buildMatmul backward cuBLASLt bgrad epilogue requires bgrad_output.");
    }
    if (bgrad_output.has_value() && !compiled_matmul->bgrad_output_dtype.has_value()) {
        throw std::runtime_error("buildMatmul received bgrad_output but the compiled matmul does not declare one.");
    }
    if (compiled_matmul->backward_epilogue != MatmulBackwardEpilogue::Default && compiled_matmul->epilogue != MatmulEpilogue::Default) {
        throw std::runtime_error("buildMatmul cannot combine forward and backward cuBLASLt epilogues in one stage.");
    }

    bool use_bias_epilogue = false;
    if (compiled_matmul->op == ExprOp::GEMM) {
        if (!addend.has_value()) {
            throw std::runtime_error("buildMatmul requires an addend tensor for GEMM.");
        }
        const size_t addend_rank = addend.value().getDimensions().size();
        use_bias_epilogue = addend_rank == 1;
        if (addend_rank != 1 && addend_rank != 2) {
            throw std::runtime_error("buildMatmul currently supports rank-2 GEMM addends or rank-1 bias epilogue vectors.");
        }
        if (compiled_matmul->transpose_aux) {
            throw std::runtime_error("GEMM transpose_aux/transposeC is not supported by CublasMatrixMultiply in this staged path.");
        }
    }

    int32_t a_rows = 0;
    int32_t a_cols = 0;
    int32_t b_rows = 0;
    int32_t b_cols = 0;
    int32_t ld_a = 0;
    int32_t ld_b = 0;
    int32_t ld_c = 0;
    int32_t ld_d = 0;
    bool backend_transpose_a = compiled_matmul->transpose_lhs;
    bool backend_transpose_b = compiled_matmul->transpose_rhs;
    bool backend_transpose_c = compiled_matmul->transpose_aux;
    CublasStridedBatchConfig batch_config = CublasStridedBatchConfig::single();

    if (plain_matmul) {
        // One group of a grouped MATMUL is planned over its own [batch, rows, cols] layouts.
        const BatchedMatmulLayoutPlan layout_plan =
            group.has_value()
                ? planBatchedMatmulLayout(group->lhs,
                                          group->rhs,
                                          group->output,
                                          compiled_matmul->transpose_lhs,
                                          compiled_matmul->transpose_rhs)
                : planBatchedMatmulLayout(lhs, rhs, output, compiled_matmul->transpose_lhs, compiled_matmul->transpose_rhs);
        if (!layout_plan.canLowerWithoutMaterialization()) {
            throw std::runtime_error(
                "Expression MATMUL layout cannot be consumed directly by cuBLASLt without materialization/postprocessing. "
                "Plain MATMUL lowering does not materialize operands; use a directly addressable view/layout.");
        }
        if (!layout_plan.grouping.isSingleStridedBatch()) {
            throw std::runtime_error(
                "Expression MATMUL buildMatmul received a layout that requires multiple regular strided-batched groups. "
                "The Expression lowering layer must decompose it into single-group operands before building cuBLASLt kernels.");
        }

        a_rows = checkedMatmulInt32(layout_plan.lhs_matrix.stored_rows, "lhs rows");
        a_cols = checkedMatmulInt32(layout_plan.lhs_matrix.stored_cols, "lhs columns");
        b_rows = checkedMatmulInt32(layout_plan.rhs_matrix.stored_rows, "rhs rows");
        b_cols = checkedMatmulInt32(layout_plan.rhs_matrix.stored_cols, "rhs columns");
        ld_a = checkedMatmulInt32(layout_plan.lhs_matrix.leading_dimension, "lhs leading dimension");
        ld_b = checkedMatmulInt32(layout_plan.rhs_matrix.leading_dimension, "rhs leading dimension");
        ld_d = checkedMatmulInt32(layout_plan.output_matrix.leading_dimension, "output leading dimension");
        ld_c = ld_d;
        backend_transpose_a = layout_plan.lhs_matrix.backend_transpose;
        backend_transpose_b = layout_plan.rhs_matrix.backend_transpose;
        backend_transpose_c = false;

        if (layout_plan.grouping.batch_count > 1) {
            batch_config = CublasStridedBatchConfig::strided(
                checkedMatmulInt32(layout_plan.grouping.batch_count, "batch count"),
                checkedMatmulInt64(layout_plan.grouping.lhs_batch_stride_elements, "lhs batch stride"),
                checkedMatmulInt64(layout_plan.grouping.rhs_batch_stride_elements, "rhs batch stride"),
                checkedMatmulInt64(layout_plan.grouping.output_batch_stride_elements, "output C batch stride"),
                checkedMatmulInt64(layout_plan.grouping.output_batch_stride_elements, "output D batch stride"));
        }
    } else {
        // GEMM and epilogue stages read dense row-major operands (the stage guard keeps strided values away).
        if (!lhs.isDenseContiguous() || !rhs.isDenseContiguous()) {
            throw std::runtime_error("GEMM and fused MATMUL epilogues require dense lhs and rhs operands.");
        }
        const std::vector<uint64_t>& lhs_dims = lhs.getDimensions();
        const std::vector<uint64_t>& rhs_dims = rhs.getDimensions();
        a_rows = checkedMatmulInt32(lhs_dims[0], "lhs rows");
        a_cols = checkedMatmulInt32(lhs_dims[1], "lhs columns");
        b_rows = checkedMatmulInt32(rhs_dims[0], "rhs rows");
        b_cols = checkedMatmulInt32(rhs_dims[1], "rhs columns");
        ld_a = checkedMatmulInt32(lhs_dims[1], "lhs leading dimension");
        ld_b = checkedMatmulInt32(rhs_dims[1], "rhs leading dimension");
        ld_d = leadingDimensionForStoredMatrix(output);
        ld_c = addend.has_value() ? (use_bias_epilogue ? ld_d : leadingDimensionForStoredMatrix(addend.value())) : ld_d;
    }

    if (bucketed_packed_rows) {
        if (batch_config.isBatched()) {
            throw std::runtime_error("Packed-row bucketed expression matmul does not support strided-batched layouts.");
        }
        const int32_t capacity = checkedMatmulInt32(compiled_matmul->packed_row_capacity, "packed row capacity");
        if ((compiled_matmul->packed_row_binding == MatmulPackedRowBinding::RowsA ||
             compiled_matmul->packed_row_binding == MatmulPackedRowBinding::RowsAAndRowsB) && a_rows != capacity) {
            throw std::runtime_error("Packed-row expression matmul rowsA does not match its declared full capacity.");
        }
        if ((compiled_matmul->packed_row_binding == MatmulPackedRowBinding::RowsB ||
             compiled_matmul->packed_row_binding == MatmulPackedRowBinding::RowsAAndRowsB) && b_rows != capacity) {
            throw std::runtime_error("Packed-row expression matmul rowsB does not match its declared full capacity.");
        }
    }

    const CublasMatrixMultiply::MatmulDataTypes dataTypes{
        lhs.getDataType(),
        rhs.getDataType(),
        addend.has_value() ? (use_bias_epilogue ? output.getDescriptor().getDataType() : addend.value().getDescriptor().getDataType())
                           : output.getDescriptor().getDataType(),
        output.getDescriptor().getDataType(),
        compiled_matmul->compute_dtype};

    if (use_bias_epilogue && addend.value().getDescriptor().getDataType() != output.getDescriptor().getDataType()) {
        throw std::runtime_error("GEMM bias epilogue requires the bias dtype to match the output dtype.");
    }
    const bool use_backward_epilogue = compiled_matmul->backward_epilogue != MatmulBackwardEpilogue::Default;
    if ((compiled_matmul->epilogue != MatmulEpilogue::Default || use_bias_epilogue || use_backward_epilogue) &&
        (compiled_matmul->transpose_lhs || compiled_matmul->transpose_rhs || compiled_matmul->transpose_aux)) {
        throw std::runtime_error("cuBLASLt GEMM epilogue fusion currently supports only non-transposed row-major matmul/gemm stages.");
    }
    if (use_backward_epilogue && epilogue_aux.has_value() && compiled_matmul->epilogue_aux_dtype.has_value() &&
        epilogue_aux.value().getDescriptor().getDataType() != compiled_matmul->epilogue_aux_dtype.value()) {
        throw std::runtime_error("buildMatmul epilogue_aux dtype does not match the compiled matmul dtype plan.");
    }
    if (compiled_matmul->forward_epilogue_aux) {
        if (use_backward_epilogue || compiled_matmul->epilogue != MatmulEpilogue::Gelu) {
            throw std::runtime_error("buildMatmul forward epilogue aux is valid only for a forward GELU epilogue.");
        }
        if (!epilogue_aux.has_value()) {
            throw std::runtime_error("buildMatmul forward GELU epilogue requires an auxiliary output tensor.");
        }
        if (epilogue_aux.value().getDescriptor() != output.getDescriptor()) {
            throw std::runtime_error("buildMatmul forward GELU epilogue aux descriptor must match the output descriptor.");
        }
        if (output.getDimensions().size() != 2 || (output.getDimensions()[1] % 8U) != 0U) {
            throw std::runtime_error("buildMatmul forward GELU epilogue aux requires output columns divisible by 8.");
        }
    }
    if (bgrad_output.has_value()) {
        if (bgrad_output.value().getDimensions().size() != 1 || bgrad_output.value().getDimensions()[0] != output.getDimensions()[1]) {
            throw std::runtime_error("buildMatmul bgrad_output must be a rank-1 tensor with one element per output column.");
        }
        if (bgrad_output.value().getDescriptor().getDataType() != compiled_matmul->bgrad_output_dtype.value()) {
            throw std::runtime_error("buildMatmul bgrad_output dtype does not match the compiled matmul dtype plan.");
        }
    }
    if (dataTypes.A != compiled_matmul->lhs_dtype || dataTypes.B != compiled_matmul->rhs_dtype ||
        dataTypes.C != (compiled_matmul->op == ExprOp::GEMM ? compiled_matmul->aux_dtype : compiled_matmul->output_dtype) ||
        dataTypes.D != compiled_matmul->output_dtype) {
        throw std::runtime_error("buildMatmul tensor dtypes do not match the compiled matmul dtype plan.");
    }

    const bool use_cublaslt_epilogue_wrapper =
        use_bias_epilogue || compiled_matmul->epilogue != MatmulEpilogue::Default || use_backward_epilogue;

    MatmulCacheKey key(compiled_matmul->op,
                       a_rows,
                       a_cols,
                       b_rows,
                       b_cols,
                       ld_a,
                       ld_b,
                       ld_c,
                       ld_d,
                       backend_transpose_a,
                       backend_transpose_b,
                       backend_transpose_c,
                       batch_config,
                       use_bias_epilogue,
                       compiled_matmul->epilogue,
                       compiled_matmul->backward_epilogue,
                       compiled_matmul->forward_epilogue_aux,
                       bgrad_output.has_value(),
                       dataTypes.A,
                       dataTypes.B,
                       dataTypes.C,
                       dataTypes.D,
                       dataTypes.compute,
                       device_num);

    // cuBLASLt picks algorithms assuming 256-byte-aligned operand pointers unless told otherwise; a
    // grouped-matmul group or a slice can start anywhere. C is the matrix addend or the output.
    const TensorSpan lhs_operand = group.has_value() ? group->lhs.getStorage() : lhs.getStorage();
    const TensorSpan rhs_operand = group.has_value() ? group->rhs.getStorage() : rhs.getStorage();
    const TensorSpan output_operand = group.has_value() ? group->output.getStorage() : TensorSpan(output);
    const TensorSpan c_operand = addend.has_value() && !use_bias_epilogue ? TensorSpan(addend.value()) : output_operand;
    const CublasOperandAlignment alignment = CublasKernel::operandAlignmentOf(lhs_operand, rhs_operand, c_operand, output_operand);

    auto built = std::make_unique<BuiltMatmul>(key);
    bool kernelWillRunOnGpu = false;
    const bool print_verbose_matmul_diagnostics = thorMatmulDiagnosticsVerbose();
    const char* diagnostic_path = "unknown";

    if (bucketed_packed_rows) {
        BucketedCublasGemmShape shape{a_rows, a_cols, b_rows, b_cols, ld_a, ld_b, ld_c, ld_d,
                                      backend_transpose_a, backend_transpose_b, backend_transpose_c};
        built->bucketed_cublas_gemm = BucketedCublasGemm::build(device_num,
                                                                 compiled_matmul->packed_row_capacity,
                                                                 shape,
                                                                 toBucketedRowBinding(compiled_matmul->packed_row_binding),
                                                                 dataTypes,
                                                                 print_verbose_matmul_diagnostics,
                                                                 alignment);
        built->workspace_bytes = built->bucketed_cublas_gemm->getWorkspaceSizeInBytes();
        kernelWillRunOnGpu = true;
        diagnostic_path = "packed-row-bucketed-matmul";
    } else if (compiled_matmul->op == ExprOp::MATMUL && !use_cublaslt_epilogue_wrapper) {
        if (batch_config.isBatched()) {
            if (dataTypes.A == DataType::FP8_E4M3 || dataTypes.A == DataType::FP8_E5M2 || dataTypes.B == DataType::FP8_E4M3 ||
                dataTypes.B == DataType::FP8_E5M2) {
                throw std::runtime_error(
                    "Expression strided-batched MATMUL does not yet support FP8 because the centralized FP8 transpose-workspace path "
                    "is not batch-aware.");
            }
            CublasMatrixMultiply::instance().chooseOptimalStridedBatchedGemmKernel(device_num,
                                                                                    a_rows,
                                                                                    a_cols,
                                                                                    b_rows,
                                                                                    b_cols,
                                                                                    ld_a,
                                                                                    ld_b,
                                                                                    ld_c,
                                                                                    ld_d,
                                                                                    backend_transpose_a,
                                                                                    backend_transpose_b,
                                                                                    backend_transpose_c,
                                                                                    dataTypes,
                                                                                    batch_config,
                                                                                    print_verbose_matmul_diagnostics,
                                                                                    alignment);
            diagnostic_path = "optimal-strided-batched-matmul-picker";
        } else {
            CublasMatrixMultiply::instance().chooseOptimalMatrixMultiplyKernel(device_num,
                                                                               a_rows,
                                                                               a_cols,
                                                                               b_rows,
                                                                               b_cols,
                                                                               ld_a,
                                                                               ld_b,
                                                                               ld_d,
                                                                               backend_transpose_a,
                                                                               backend_transpose_b,
                                                                               dataTypes,
                                                                               print_verbose_matmul_diagnostics,
                                                                               alignment);
            diagnostic_path = "optimal-matmul-picker";
        }
        built->cublas_kernel = CublasMatrixMultiply::instance().materializeSelectedGemmKernel(device_num,
                                                                                    a_rows,
                                                                                    a_cols,
                                                                                    b_rows,
                                                                                    b_cols,
                                                                                    ld_a,
                                                                                    ld_b,
                                                                                    ld_c,
                                                                                    ld_d,
                                                                                    backend_transpose_a,
                                                                                    backend_transpose_b,
                                                                                    backend_transpose_c,
                                                                                    dataTypes,
                                                                                    true,
                                                                                    batch_config,
                                                                                    alignment);
        built->workspace_bytes = built->cublas_kernel->getWorkspaceSizeInBytes(device_num);
        kernelWillRunOnGpu = true;
    } else if (use_cublaslt_epilogue_wrapper) {
        diagnostic_path = "epilogue-workspace-wrapper";
        if (use_backward_epilogue) {
            if (!epilogue_aux.has_value()) {
                throw std::runtime_error("buildMatmul backward cuBLASLt epilogue requires epilogue_aux.");
            }
            built->epilogue_plan = CublasMatrixMultiply::instance().buildGemmWithBackwardEpiloguePlan(
                device_num,
                a_rows,
                a_cols,
                b_rows,
                b_cols,
                ld_a,
                ld_b,
                ld_c,
                ld_d,
                compiled_matmul->transpose_lhs,
                compiled_matmul->transpose_rhs,
                dataTypes,
                toCublasBackwardEpilogueFusion(compiled_matmul->backward_epilogue),
                addend.has_value(),
                epilogue_aux.value(),
                bgrad_output,
                std::nullopt,
                std::nullopt,
                alignment);
            kernelWillRunOnGpu = static_cast<bool>(built->epilogue_plan);
            if (kernelWillRunOnGpu) {
                built->epilogue_algorithm = built->epilogue_plan->algorithm;
                built->workspace_bytes = built->epilogue_plan->algorithm.workspace_size_in_bytes;
            }
        } else {
            built->epilogue_plan =
                CublasMatrixMultiply::instance().buildGemmWithEpiloguePlan(device_num,
                                                                           a_rows,
                                                                           a_cols,
                                                                           b_rows,
                                                                           b_cols,
                                                                           ld_a,
                                                                           ld_b,
                                                                           ld_c,
                                                                           ld_d,
                                                                           compiled_matmul->transpose_lhs,
                                                                           compiled_matmul->transpose_rhs,
                                                                           dataTypes,
                                                                           toCublasEpilogueFusion(compiled_matmul->epilogue),
                                                                           addend,
                                                                           use_bias_epilogue,
                                                                           std::nullopt,
                                                                           std::nullopt,
                                                                           compiled_matmul->forward_epilogue_aux ? epilogue_aux : std::nullopt,
                                                                           alignment);
            kernelWillRunOnGpu = static_cast<bool>(built->epilogue_plan);
            if (kernelWillRunOnGpu) {
                built->epilogue_algorithm = built->epilogue_plan->algorithm;
                built->workspace_bytes = built->epilogue_plan->algorithm.workspace_size_in_bytes;
            }
        }
    } else {
        CublasMatrixMultiply::instance().chooseOptimalGemmKernel(device_num,
                                                                 a_rows,
                                                                 a_cols,
                                                                 b_rows,
                                                                 b_cols,
                                                                 ld_a,
                                                                 ld_b,
                                                                 ld_c,
                                                                 ld_d,
                                                                 compiled_matmul->transpose_lhs,
                                                                 compiled_matmul->transpose_rhs,
                                                                 compiled_matmul->transpose_aux,
                                                                 dataTypes,
                                                                 print_verbose_matmul_diagnostics,
                                                                 alignment);
        diagnostic_path = "optimal-gemm-picker";
        built->cublas_kernel = CublasMatrixMultiply::instance().materializeSelectedGemmKernel(device_num,
                                                                                    a_rows,
                                                                                    a_cols,
                                                                                    b_rows,
                                                                                    b_cols,
                                                                                    ld_a,
                                                                                    ld_b,
                                                                                    ld_c,
                                                                                    ld_d,
                                                                                    compiled_matmul->transpose_lhs,
                                                                                    compiled_matmul->transpose_rhs,
                                                                                    compiled_matmul->transpose_aux,
                                                                                    dataTypes,
                                                                                    true,
                                                                                    CublasStridedBatchConfig::single(),
                                                                                    alignment);
        built->workspace_bytes = built->cublas_kernel->getWorkspaceSizeInBytes(device_num);
        kernelWillRunOnGpu = true;
    }

    if (!kernelWillRunOnGpu) {
        throw std::runtime_error("No GPU kernel available for the staged matmul/gemm configuration.");
    }

    if (thorMatmulDiagnosticsEnabled()) {
        std::ostringstream diagnostic_key;
        diagnostic_key << "build:" << diagnostic_path << ':' << device_num << ':' << matmulExprOpName(compiled_matmul->op) << ':' << a_rows
                       << 'x' << a_cols << ':' << b_rows << 'x' << b_cols << ":ld=" << ld_a << ',' << ld_b << ',' << ld_c << ',' << ld_d
                       << ":trans=" << static_cast<int>(compiled_matmul->transpose_lhs) << static_cast<int>(compiled_matmul->transpose_rhs)
                       << static_cast<int>(compiled_matmul->transpose_aux) << ":bias=" << static_cast<int>(use_bias_epilogue)
                       << ":epilogue=" << matmulEpilogueName(compiled_matmul->epilogue)
                       << ":backward_epilogue=" << matmulBackwardEpilogueName(compiled_matmul->backward_epilogue)
                       << ":bgrad=" << static_cast<int>(bgrad_output.has_value())
                       << ":dtypes=" << TensorDescriptor::getElementTypeName(dataTypes.A) << ','
                       << TensorDescriptor::getElementTypeName(dataTypes.B) << ',' << TensorDescriptor::getElementTypeName(dataTypes.C)
                       << ',' << TensorDescriptor::getElementTypeName(dataTypes.D) << ','
                       << TensorDescriptor::getElementTypeName(dataTypes.compute) << ":batch=" << batch_config.batchCount
                       << ":backend_transpose=" << static_cast<int>(backend_transpose_a) << static_cast<int>(backend_transpose_b)
                       << static_cast<int>(backend_transpose_c) << ":align=" << alignment.a << ',' << alignment.b << ',' << alignment.c << ',' << alignment.d;
        // The chosen kernel, so two builds of one shape show whether they run the same cuBLASLt algorithm.
        std::string chosen_kernel =
            built->cublas_kernel.has_value() ? built->cublas_kernel->toString(device_num) : std::string("(not a selected CublasKernel)");
        while (!chosen_kernel.empty() && (chosen_kernel.back() == '\n' || chosen_kernel.back() == ' ')) {
            chosen_kernel.pop_back();
        }
        diagnostic_key << ":kernel=" << chosen_kernel;
        if (shouldPrintStampedMatmulDiagnosticOnce(diagnostic_key.str())) {
            std::fprintf(stderr,
                         "THOR_MATMUL_DIAGNOSTIC build path=%s op=%s gpu=%d A=%dx%d B=%dx%d ld=%d,%d,%d,%d "
                         "transpose=%d,%d,%d bias_epilogue=%d epilogue=%s backward_epilogue=%s bgrad_epilogue=%d "
                         "workspace_bytes=%zu dtypes=%s,%s,%s,%s compute=%s\n",
                         diagnostic_path,
                         matmulExprOpName(compiled_matmul->op),
                         device_num,
                         a_rows,
                         a_cols,
                         b_rows,
                         b_cols,
                         ld_a,
                         ld_b,
                         ld_c,
                         ld_d,
                         static_cast<int>(compiled_matmul->transpose_lhs),
                         static_cast<int>(compiled_matmul->transpose_rhs),
                         static_cast<int>(compiled_matmul->transpose_aux),
                         static_cast<int>(use_bias_epilogue),
                         matmulEpilogueName(compiled_matmul->epilogue),
                         matmulBackwardEpilogueName(compiled_matmul->backward_epilogue),
                         static_cast<int>(bgrad_output.has_value()),
                         built->workspace_bytes,
                         TensorDescriptor::getElementTypeName(dataTypes.A).c_str(),
                         TensorDescriptor::getElementTypeName(dataTypes.B).c_str(),
                         TensorDescriptor::getElementTypeName(dataTypes.C).c_str(),
                         TensorDescriptor::getElementTypeName(dataTypes.D).c_str(),
                         TensorDescriptor::getElementTypeName(dataTypes.compute).c_str());
            std::fprintf(stderr,
                         "THOR_MATMUL_DIAGNOSTIC   batch=%llu backend_transpose=%d,%d,%d align=%u,%u,%u,%u kernel=%s\n",
                         static_cast<unsigned long long>(batch_config.batchCount),
                         static_cast<int>(backend_transpose_a),
                         static_cast<int>(backend_transpose_b),
                         static_cast<int>(backend_transpose_c),
                         alignment.a,
                         alignment.b,
                         alignment.c,
                         alignment.d,
                         chosen_kernel.c_str());
        }
    }

    return built;
}

std::shared_ptr<BuiltConvolution> StampedEquation::buildConvolution(const std::shared_ptr<CompiledConvolution>& compiled_convolution,
                                                                    const ConvolutionOperand& input,
                                                                    const ConvolutionOperand& filter,
                                                                    const ConvolutionOperand& output,
                                                                    const Stream& stream,
                                                                    int device_num) {
    (void)device_num;
    if (!compiled_convolution) {
        throw std::runtime_error("buildConvolution requires non-null compiled payload.");
    }
    const bool is_3d = compiled_convolution->is_3d;
    const size_t expected_rank = is_3d ? 5 : 4;
    if (input.dims.size() != expected_rank || filter.dims.size() != expected_rank ||
        output.dims.size() != expected_rank) {
        throw std::runtime_error(is_3d ? "buildConvolution expected rank-5 tensors for CONV3D."
                                       : "buildConvolution expected rank-4 tensors for CONV2D.");
    }
    const uint64_t groups = compiled_convolution->groups;
    if (groups == 0 || input.dims[1] != filter.dims[1] * groups ||
        output.dims[1] != filter.dims[0] || output.dims[1] % groups != 0) {
        throw std::runtime_error("buildConvolution received invalid grouped convolution channel geometry.");
    }

    auto built = std::make_shared<BuiltConvolution>();
    built->use_cudnn_frontend = true;

    const char* prefix = is_3d ? "conv3d" : "conv2d";
    if (is_3d) {
        validateConv3dSpatial(compiled_convolution->spatial_3d);
    }
    const auto strides = is_3d ? convolutionFrontendStrides(compiled_convolution->spatial_3d)
                               : convolutionFrontendStrides(compiled_convolution->spatial_2d);
    const auto dilations = is_3d ? convolutionFrontendDilations(compiled_convolution->spatial_3d)
                                 : convolutionFrontendDilations(compiled_convolution->spatial_2d);
    const auto pre_padding = is_3d ? convolutionFrontendPrePadding(compiled_convolution->spatial_3d)
                                   : convolutionFrontendPrePadding(compiled_convolution->spatial_2d);
    const auto post_padding = is_3d ? convolutionFrontendPostPadding(compiled_convolution->spatial_3d)
                                    : convolutionFrontendPostPadding(compiled_convolution->spatial_2d);

    const auto graph_factory = [&]() {
        auto graph = std::make_shared<fe::graph::Graph>();
        graph->set_io_data_type(toFrontendDataType(compiled_convolution->output_dtype))
            .set_intermediate_data_type(toFrontendDataType(compiled_convolution->compute_dtype))
            .set_compute_data_type(toFrontendDataType(compiled_convolution->compute_dtype));

        auto x = createFrontendConvolutionTensor(graph,
                                                 std::string(prefix) + "_x",
                                                 CUDNN_FRONTEND_CONV_X_UID,
                                                 input.dims,
                                                 compiled_convolution->input_dtype);
        auto w = createFrontendConvolutionTensor(graph,
                                                 std::string(prefix) + "_w",
                                                 CUDNN_FRONTEND_CONV_W_UID,
                                                 filter.dims,
                                                 compiled_convolution->filter_dtype);

        auto conv_attrs = fe::graph::Conv_fprop_attributes()
                              .set_name(std::string("thor_expr_") + prefix + "_fprop")
                              .set_stride(strides)
                              .set_dilation(dilations)
                              .set_compute_data_type(toFrontendDataType(compiled_convolution->compute_dtype))
                              .set_convolution_mode(fe::ConvolutionMode_t::CROSS_CORRELATION);
        conv_attrs.set_pre_padding(pre_padding);
        conv_attrs.set_post_padding(post_padding);

        auto y = graph->conv_fprop(x, w, conv_attrs);
        setFrontendConvolutionOutputTensor(
            y, std::string(prefix) + "_y", CUDNN_FRONTEND_CONV_Y_UID, output.dims, compiled_convolution->output_dtype);
        return graph;
    };

    std::vector<FrontendConvolutionAutotuneBinding> autotune_bindings = {
        {CUDNN_FRONTEND_CONV_X_UID, input, true}, {CUDNN_FRONTEND_CONV_W_UID, filter, true}, {CUDNN_FRONTEND_CONV_Y_UID, output, true}};
    FrontendConvolutionCorrectnessValidation correctness_validation;
    correctness_validation.lhs_uid = CUDNN_FRONTEND_CONV_X_UID;
    correctness_validation.rhs_uid = CUDNN_FRONTEND_CONV_W_UID;
    correctness_validation.output_uid = CUDNN_FRONTEND_CONV_Y_UID;
    correctness_validation.spec.kind = ConvolutionKernelValidationKind::Forward;
    correctness_validation.spec.is_3d = is_3d;
    correctness_validation.spec.groups = groups;
    correctness_validation.spec.stride_d = is_3d ? compiled_convolution->spatial_3d.stride_d : 1;
    correctness_validation.spec.stride_h = is_3d ? compiled_convolution->spatial_3d.stride_h : compiled_convolution->spatial_2d.stride_h;
    correctness_validation.spec.stride_w = is_3d ? compiled_convolution->spatial_3d.stride_w : compiled_convolution->spatial_2d.stride_w;
    correctness_validation.spec.pre_padding_d = is_3d ? compiled_convolution->spatial_3d.pre_padding_d : 0;
    correctness_validation.spec.pre_padding_h = is_3d ? compiled_convolution->spatial_3d.pre_padding_h : compiled_convolution->spatial_2d.pre_padding_h;
    correctness_validation.spec.pre_padding_w = is_3d ? compiled_convolution->spatial_3d.pre_padding_w : compiled_convolution->spatial_2d.pre_padding_w;
    correctness_validation.spec.dilation_d = is_3d ? compiled_convolution->spatial_3d.dilation_d : 1;
    correctness_validation.spec.dilation_h =
        is_3d ? compiled_convolution->spatial_3d.dilation_h : compiled_convolution->spatial_2d.dilation_h;
    correctness_validation.spec.dilation_w =
        is_3d ? compiled_convolution->spatial_3d.dilation_w : compiled_convolution->spatial_2d.dilation_w;
    correctness_validation.spec.compute_dtype = compiled_convolution->compute_dtype;
    const std::string selection_cache_key = frontendConvolutionSelectionCacheKey(stream,
                                                                                  ConvolutionKernelValidationKind::Forward,
                                                                                  is_3d,
                                                                                  groups,
                                                                                  compiled_convolution->compute_dtype,
                                                                                  strides,
                                                                                  dilations,
                                                                                  pre_padding,
                                                                                  post_padding,
                                                                                  autotune_bindings);
    prepareFrontendConvolutionExecutable(*built,
                                         stream,
                                         selection_cache_key,
                                         autotune_bindings,
                                         input.getPlacement(),
                                         is_3d ? "CONV3D forward" : "CONV2D forward",
                                         graph_factory,
                                         compiled_convolution->compute_dtype,
                                         compiled_convolution->input_dtype,
                                         compiled_convolution->filter_dtype,
                                         correctness_validation);
    return built;
}

std::shared_ptr<BuiltConvolution> StampedEquation::buildConvolutionBackward(
    const std::shared_ptr<CompiledConvolutionBackward>& compiled_convolution_backward,
    const ConvolutionOperand& input,
    const ConvolutionOperand& grad_output,
    const ConvolutionOperand& output,
    const Stream& stream,
    int device_num) {
    (void)device_num;
    if (!compiled_convolution_backward) {
        throw std::runtime_error("buildConvolutionBackward requires non-null compiled payload.");
    }

    const bool is_backward_data = compiled_convolution_backward->op == ExprOp::CONV2D_BACKWARD_DATA ||
                                  compiled_convolution_backward->op == ExprOp::CONV3D_BACKWARD_DATA;
    const bool is_backward_filter = compiled_convolution_backward->op == ExprOp::CONV2D_BACKWARD_FILTER ||
                                    compiled_convolution_backward->op == ExprOp::CONV3D_BACKWARD_FILTER;
    if (!is_backward_data && !is_backward_filter) {
        throw std::runtime_error("buildConvolutionBackward received unsupported convolution backward op.");
    }

    const bool is_3d = compiled_convolution_backward->op == ExprOp::CONV3D_BACKWARD_DATA ||
                       compiled_convolution_backward->op == ExprOp::CONV3D_BACKWARD_FILTER;
    const size_t expected_rank = is_3d ? 5 : 4;
    if (input.dims.size() != expected_rank || grad_output.dims.size() != expected_rank ||
        output.dims.size() != expected_rank) {
        throw std::runtime_error(is_3d ? "buildConvolutionBackward expected rank-5 tensors for CONV3D backward."
                                       : "buildConvolutionBackward expected rank-4 tensors for CONV2D backward.");
    }
    const uint64_t groups = compiled_convolution_backward->groups;
    if (groups == 0 || grad_output.dims[1] % groups != 0) {
        throw std::runtime_error("buildConvolutionBackward received invalid grouped convolution channel geometry.");
    }
    if (is_backward_data) {
        if (output.dims[1] != input.dims[1] * groups ||
            grad_output.dims[1] != input.dims[0]) {
            throw std::runtime_error("buildConvolutionBackward received invalid grouped dgrad channel geometry.");
        }
    } else if (input.dims[1] != output.dims[1] * groups ||
               grad_output.dims[1] != output.dims[0]) {
        throw std::runtime_error("buildConvolutionBackward received invalid grouped wgrad channel geometry.");
    }

    auto built = std::make_shared<BuiltConvolution>();
    built->use_cudnn_frontend = true;

    const char* prefix = is_3d ? "conv3d" : "conv2d";
    if (is_3d) {
        validateConv3dSpatial(compiled_convolution_backward->spatial_3d);
    }
    const auto strides = is_3d ? convolutionFrontendStrides(compiled_convolution_backward->spatial_3d)
                               : convolutionFrontendStrides(compiled_convolution_backward->spatial_2d);
    const auto dilations = is_3d ? convolutionFrontendDilations(compiled_convolution_backward->spatial_3d)
                                 : convolutionFrontendDilations(compiled_convolution_backward->spatial_2d);
    const auto pre_padding = is_3d ? convolutionFrontendPrePadding(compiled_convolution_backward->spatial_3d)
                                   : convolutionFrontendPrePadding(compiled_convolution_backward->spatial_2d);
    const auto post_padding = is_3d ? convolutionFrontendPostPadding(compiled_convolution_backward->spatial_3d)
                                    : convolutionFrontendPostPadding(compiled_convolution_backward->spatial_2d);
    const fe::DataType_t compute_dtype = toFrontendDataType(compiled_convolution_backward->compute_dtype);

    if (is_backward_data) {
        const auto graph_factory = [&]() {
            auto graph = std::make_shared<fe::graph::Graph>();
            graph->set_io_data_type(toFrontendDataType(compiled_convolution_backward->output_dtype))
                .set_intermediate_data_type(toFrontendDataType(compiled_convolution_backward->compute_dtype))
                .set_compute_data_type(toFrontendDataType(compiled_convolution_backward->compute_dtype));

            auto w = createFrontendConvolutionTensor(graph,
                                                     std::string(prefix) + "_bwd_data_w",
                                                     CUDNN_FRONTEND_CONV_W_UID,
                                                     input.dims,
                                                     compiled_convolution_backward->input_dtype);
            auto dy = createFrontendConvolutionTensor(graph,
                                                      std::string(prefix) + "_bwd_data_dy",
                                                      CUDNN_FRONTEND_CONV_Y_UID,
                                                      grad_output.dims,
                                                      compiled_convolution_backward->grad_output_dtype);
            auto conv_attrs = fe::graph::Conv_dgrad_attributes()
                                  .set_name(std::string("thor_expr_") + prefix + "_dgrad")
                                  .set_stride(strides)
                                  .set_dilation(dilations)
                                  .set_compute_data_type(compute_dtype)
                                  .set_convolution_mode(fe::ConvolutionMode_t::CROSS_CORRELATION);
            conv_attrs.set_pre_padding(pre_padding);
            conv_attrs.set_post_padding(post_padding);

            auto dx = graph->conv_dgrad(dy, w, conv_attrs);
            setFrontendConvolutionOutputTensor(dx,
                                               std::string(prefix) + "_bwd_data_dx",
                                               CUDNN_FRONTEND_CONV_X_UID,
                                               output.dims,
                                               compiled_convolution_backward->output_dtype);
            return graph;
        };

        std::vector<FrontendConvolutionAutotuneBinding> autotune_bindings = {{CUDNN_FRONTEND_CONV_W_UID, input, true},
                                                                             {CUDNN_FRONTEND_CONV_Y_UID, grad_output, true},
                                                                             {CUDNN_FRONTEND_CONV_X_UID, output, true}};
        FrontendConvolutionCorrectnessValidation correctness_validation;
        correctness_validation.lhs_uid = CUDNN_FRONTEND_CONV_W_UID;
        correctness_validation.rhs_uid = CUDNN_FRONTEND_CONV_Y_UID;
        correctness_validation.output_uid = CUDNN_FRONTEND_CONV_X_UID;
        correctness_validation.spec.kind = ConvolutionKernelValidationKind::BackwardData;
        correctness_validation.spec.is_3d = is_3d;
        correctness_validation.spec.groups = groups;
        correctness_validation.spec.stride_d = is_3d ? compiled_convolution_backward->spatial_3d.stride_d : 1;
        correctness_validation.spec.stride_h =
            is_3d ? compiled_convolution_backward->spatial_3d.stride_h : compiled_convolution_backward->spatial_2d.stride_h;
        correctness_validation.spec.stride_w =
            is_3d ? compiled_convolution_backward->spatial_3d.stride_w : compiled_convolution_backward->spatial_2d.stride_w;
        correctness_validation.spec.pre_padding_d = is_3d ? compiled_convolution_backward->spatial_3d.pre_padding_d : 0;
        correctness_validation.spec.pre_padding_h =
            is_3d ? compiled_convolution_backward->spatial_3d.pre_padding_h : compiled_convolution_backward->spatial_2d.pre_padding_h;
        correctness_validation.spec.pre_padding_w =
            is_3d ? compiled_convolution_backward->spatial_3d.pre_padding_w : compiled_convolution_backward->spatial_2d.pre_padding_w;
        correctness_validation.spec.dilation_d = is_3d ? compiled_convolution_backward->spatial_3d.dilation_d : 1;
        correctness_validation.spec.dilation_h =
            is_3d ? compiled_convolution_backward->spatial_3d.dilation_h : compiled_convolution_backward->spatial_2d.dilation_h;
        correctness_validation.spec.dilation_w =
            is_3d ? compiled_convolution_backward->spatial_3d.dilation_w : compiled_convolution_backward->spatial_2d.dilation_w;
        correctness_validation.spec.compute_dtype = compiled_convolution_backward->compute_dtype;
        const std::string selection_cache_key = frontendConvolutionSelectionCacheKey(stream,
                                                                                      ConvolutionKernelValidationKind::BackwardData,
                                                                                      is_3d,
                                                                                      groups,
                                                                                      compiled_convolution_backward->compute_dtype,
                                                                                      strides,
                                                                                      dilations,
                                                                                      pre_padding,
                                                                                      post_padding,
                                                                                      autotune_bindings);
        prepareFrontendConvolutionExecutable(*built,
                                             stream,
                                             selection_cache_key,
                                             autotune_bindings,
                                             output.getPlacement(),
                                             is_3d ? "CONV3D backward-data" : "CONV2D backward-data",
                                             graph_factory,
                                             compiled_convolution_backward->compute_dtype,
                                             compiled_convolution_backward->input_dtype,
                                             compiled_convolution_backward->grad_output_dtype,
                                             correctness_validation);
        return built;
    }

    const auto graph_factory = [&]() {
        auto graph = std::make_shared<fe::graph::Graph>();
        graph->set_io_data_type(toFrontendDataType(compiled_convolution_backward->output_dtype))
            .set_intermediate_data_type(toFrontendDataType(compiled_convolution_backward->compute_dtype))
            .set_compute_data_type(toFrontendDataType(compiled_convolution_backward->compute_dtype));

        auto x = createFrontendConvolutionTensor(graph,
                                                 std::string(prefix) + "_bwd_filter_x",
                                                 CUDNN_FRONTEND_CONV_X_UID,
                                                 input.dims,
                                                 compiled_convolution_backward->input_dtype);
        auto dy = createFrontendConvolutionTensor(graph,
                                                  std::string(prefix) + "_bwd_filter_dy",
                                                  CUDNN_FRONTEND_CONV_Y_UID,
                                                  grad_output.dims,
                                                  compiled_convolution_backward->grad_output_dtype);
        auto conv_attrs = fe::graph::Conv_wgrad_attributes()
                              .set_name(std::string("thor_expr_") + prefix + "_wgrad")
                              .set_stride(strides)
                              .set_dilation(dilations)
                              .set_compute_data_type(compute_dtype)
                              .set_convolution_mode(fe::ConvolutionMode_t::CROSS_CORRELATION);
        conv_attrs.set_pre_padding(pre_padding);
        conv_attrs.set_post_padding(post_padding);

        auto dw = graph->conv_wgrad(dy, x, conv_attrs);
        setFrontendConvolutionOutputTensor(dw,
                                           std::string(prefix) + "_bwd_filter_dw",
                                           CUDNN_FRONTEND_CONV_W_UID,
                                           output.dims,
                                           compiled_convolution_backward->output_dtype);
        return graph;
    };

    std::vector<FrontendConvolutionAutotuneBinding> autotune_bindings = {{CUDNN_FRONTEND_CONV_X_UID, input, true},
                                                                         {CUDNN_FRONTEND_CONV_Y_UID, grad_output, true},
                                                                         {CUDNN_FRONTEND_CONV_W_UID, output, true}};
    FrontendConvolutionCorrectnessValidation correctness_validation;
    correctness_validation.lhs_uid = CUDNN_FRONTEND_CONV_X_UID;
    correctness_validation.rhs_uid = CUDNN_FRONTEND_CONV_Y_UID;
    correctness_validation.output_uid = CUDNN_FRONTEND_CONV_W_UID;
    correctness_validation.spec.kind = ConvolutionKernelValidationKind::BackwardFilter;
    correctness_validation.spec.is_3d = is_3d;
    correctness_validation.spec.groups = groups;
    correctness_validation.spec.stride_d = is_3d ? compiled_convolution_backward->spatial_3d.stride_d : 1;
    correctness_validation.spec.stride_h =
        is_3d ? compiled_convolution_backward->spatial_3d.stride_h : compiled_convolution_backward->spatial_2d.stride_h;
    correctness_validation.spec.stride_w =
        is_3d ? compiled_convolution_backward->spatial_3d.stride_w : compiled_convolution_backward->spatial_2d.stride_w;
    correctness_validation.spec.pre_padding_d = is_3d ? compiled_convolution_backward->spatial_3d.pre_padding_d : 0;
    correctness_validation.spec.pre_padding_h =
        is_3d ? compiled_convolution_backward->spatial_3d.pre_padding_h : compiled_convolution_backward->spatial_2d.pre_padding_h;
    correctness_validation.spec.pre_padding_w =
        is_3d ? compiled_convolution_backward->spatial_3d.pre_padding_w : compiled_convolution_backward->spatial_2d.pre_padding_w;
    correctness_validation.spec.dilation_d = is_3d ? compiled_convolution_backward->spatial_3d.dilation_d : 1;
    correctness_validation.spec.dilation_h =
        is_3d ? compiled_convolution_backward->spatial_3d.dilation_h : compiled_convolution_backward->spatial_2d.dilation_h;
    correctness_validation.spec.dilation_w =
        is_3d ? compiled_convolution_backward->spatial_3d.dilation_w : compiled_convolution_backward->spatial_2d.dilation_w;
    correctness_validation.spec.compute_dtype = compiled_convolution_backward->compute_dtype;
    const std::string selection_cache_key = frontendConvolutionSelectionCacheKey(stream,
                                                                                  ConvolutionKernelValidationKind::BackwardFilter,
                                                                                  is_3d,
                                                                                  groups,
                                                                                  compiled_convolution_backward->compute_dtype,
                                                                                  strides,
                                                                                  dilations,
                                                                                  pre_padding,
                                                                                  post_padding,
                                                                                  autotune_bindings);
    prepareFrontendConvolutionExecutable(*built,
                                         stream,
                                         selection_cache_key,
                                         autotune_bindings,
                                         output.getPlacement(),
                                         is_3d ? "CONV3D backward-filter" : "CONV2D backward-filter",
                                         graph_factory,
                                         compiled_convolution_backward->compute_dtype,
                                         compiled_convolution_backward->input_dtype,
                                         compiled_convolution_backward->grad_output_dtype,
                                         correctness_validation);
    return built;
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
            // 1392: a pitched view the reducer reads in place is accepted (Reducer::pitchedCompleteLaunch).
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

std::unique_ptr<BuiltSoftmax> StampedEquation::buildSoftmax(const std::shared_ptr<CompiledSoftmax>& compiled_softmax,
                                                            const Tensor& input,
                                                            const Tensor& output) {
    if (!compiled_softmax) {
        throw std::runtime_error("buildSoftmax requires compiled_softmax.");
    }
    if (input.getDimensions() != output.getDimensions()) {
        throw std::runtime_error("Softmax input and output dimensions must match.");
    }
    if (input.getDataType() != compiled_softmax->input_dtype) {
        throw std::runtime_error("Softmax input dtype does not match compiled input dtype.");
    }
    if (output.getDataType() != compiled_softmax->output_dtype) {
        throw std::runtime_error("Softmax output dtype does not match compiled output dtype.");
    }

    auto built = std::make_unique<BuiltSoftmax>();
    built->x_desc = createCudnnSoftmaxTensorDescriptor(input.getDimensions(), compiled_softmax->input_dtype);
    built->y_desc = createCudnnSoftmaxTensorDescriptor(output.getDimensions(), compiled_softmax->output_dtype);
    return built;
}

bool StampedEquation::requiresRuntimeScalars() const {
    if (!compiledEquation) {
        return false;
    }

    for (size_t i = 0; i < compiledEquation->input_kinds.size(); ++i) {
        if (compiledEquation->input_kinds[i] == NamedInput::Kind::RuntimeScalarFp32) {
            return true;
        }
    }
    return false;
}

std::unordered_set<std::string> StampedEquation::runtimeScalarNames() const {
    std::unordered_set<std::string> names;
    if (!compiledEquation) {
        return names;
    }

    for (size_t i = 0; i < inputNames.size(); ++i) {
        if (compiledEquation->input_kinds[i] == NamedInput::Kind::RuntimeScalarFp32) {
            names.insert(inputNames[i]);
        }
    }
    return names;
}

}  // namespace ThorImplementation

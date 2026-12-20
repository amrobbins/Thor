#include "Utilities/Expression/AttentionStage.h"

#include <array>

#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"
#include "Utilities/Common/GpuMemoryDiagnostics.h"
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/EquationCompilerInternal.h"
#include "Utilities/Expression/ExprShapeRules.h"
#include "Utilities/Expression/FusedEquationInternal.h"
#include "Utilities/Expression/StampedEquationInternal.h"
#include "Utilities/TensorOperations/DeepLearning/CudnnTensorContract.h"
#include "Utilities/TensorOperations/Ragged/RowPartitionDTypePolicy.h"

// The compile functions came from EquationCompiler.cpp, which uses namespace std.
using namespace std;

namespace ThorImplementation {

namespace {

// A logical attention dim (logicalAttentionDims, ExprShapeRules.h) as cuDNN takes it.
static int64_t cudnnAttentionDim(uint64_t dim, const char* tensor_name) {
    if (dim > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        throw std::runtime_error(std::string("Attention tensor '") + tensor_name + "' dimension exceeds int64_t range.");
    }
    return static_cast<int64_t>(dim);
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
    spec.dimensions = {cudnnAttentionDim(dims.batch, tensor_name),
                       cudnnAttentionDim(dims.heads, tensor_name),
                       cudnnAttentionDim(dims.sequence_length, tensor_name),
                       cudnnAttentionDim(dims.head_dim, tensor_name)};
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
    const uint64_t semanticSequenceLength = maxSequenceLength;
    if (semanticSequenceLength == 0) {
        throw std::runtime_error(std::string("Packed ragged attention tensor '") + tensor_name +
                                 "' needs its per-row max sequence length (RaggedExpression::scaledDotProductAttention gives it).");
    }
    if (semanticSequenceLength > dims[0]) {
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

// q, k, v, o specs. A ragged attention's side with a row partition (a non-zero per-row maximum) is packed [T,H,D]
// storage read through it; a side without one is dense [B,S,H,D].
void setAttentionOperandSpecs(CudnnAttentionDescriptor& descriptor,
                              const Tensor& qTensor,
                              const Tensor& kTensor,
                              const Tensor& vTensor,
                              const Tensor& oTensor,
                              const std::array<AttentionTensorLayout, 4>& layouts,
                              bool use_ragged_offsets,
                              uint64_t ragged_query_max_sequence_length,
                              uint64_t ragged_kv_max_sequence_length,
                              uint64_t raggedBatchSize) {
    const auto [q_layout, k_layout, v_layout, o_layout] = layouts;
    if (!use_ragged_offsets) {
        descriptor.q = attentionSpecForTensor(qTensor, q_layout, "q");
        descriptor.k = attentionSpecForTensor(kTensor, k_layout, "k");
        descriptor.v = attentionSpecForTensor(vTensor, v_layout, "v");
        descriptor.o = attentionSpecForTensor(oTensor, o_layout, "o");
        return;
    }
    const bool queryRagged = ragged_query_max_sequence_length != 0;
    const bool kvRagged = ragged_kv_max_sequence_length != 0;
    if (!queryRagged && !kvRagged) {
        throw std::runtime_error("Ragged attention needs a per-row maximum on at least one side.");
    }
    if ((qTensor.getDimensions().size() == 3) != queryRagged || (oTensor.getDimensions().size() == 3) != queryRagged ||
        (kTensor.getDimensions().size() == 3) != kvRagged || (vTensor.getDimensions().size() == 3) != kvRagged) {
        throw std::runtime_error(
            "Ragged attention: a side with a row partition is packed [T,H,D] storage and a side without one dense "
            "[B,S,H,D], for Q/O and for K/V alike.");
    }
    descriptor.q = queryRagged
                       ? packedRaggedAttentionSpecForTensor(qTensor, q_layout, raggedBatchSize, ragged_query_max_sequence_length, "q")
                       : attentionSpecForTensor(qTensor, q_layout, "q");
    descriptor.o = queryRagged
                       ? packedRaggedAttentionSpecForTensor(oTensor, o_layout, raggedBatchSize, ragged_query_max_sequence_length, "o")
                       : attentionSpecForTensor(oTensor, o_layout, "o");
    descriptor.k = kvRagged ? packedRaggedAttentionSpecForTensor(kTensor, k_layout, raggedBatchSize, ragged_kv_max_sequence_length, "k")
                            : attentionSpecForTensor(kTensor, k_layout, "k");
    descriptor.v = kvRagged ? packedRaggedAttentionSpecForTensor(vTensor, v_layout, raggedBatchSize, ragged_kv_max_sequence_length, "v")
                            : attentionSpecForTensor(vTensor, v_layout, "v");
    descriptor.q.ragged = queryRagged;
    descriptor.o.ragged = queryRagged;
    descriptor.k.ragged = kvRagged;
    descriptor.v.ragged = kvRagged;
}

}  // namespace

CudnnAttentionDescriptor CompiledAttention::descriptorFor(const Tensor& qTensor,
                                                          const Tensor& kTensor,
                                                          const Tensor& vTensor,
                                                          const Tensor& oTensor,
                                                          uint64_t raggedBatchSize) const {
    CudnnAttentionDescriptor descriptor;
    setAttentionOperandSpecs(descriptor,
                             qTensor,
                             kTensor,
                             vTensor,
                             oTensor,
                             {q_layout, k_layout, v_layout, o_layout},
                             use_ragged_offsets,
                             ragged_query_max_sequence_length,
                             ragged_kv_max_sequence_length,
                             raggedBatchSize);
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
    setAttentionOperandSpecs(descriptor,
                             qTensor,
                             kTensor,
                             vTensor,
                             oTensor,
                             {q_layout, k_layout, v_layout, o_layout},
                             use_ragged_offsets,
                             ragged_query_max_sequence_length,
                             ragged_kv_max_sequence_length,
                             raggedBatchSize);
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

// A backward may read the retained state of a forward computing the same attention: every shared field equal, the
// forward's output in dO's dtype, and no FP8 forward (Thor's FP8 attention is forward-only; AutoDiff refuses its
// backward).
bool attentionConfigMatchesBackward(const CompiledAttention& forward, const CompiledAttentionBackward& backward, DataType output_dtype) {
    return static_cast<const CompiledAttentionConfig&>(forward) == static_cast<const CompiledAttentionConfig&>(backward) &&
           !forward.use_fp8_forward_scaling && forward.output_dtype == output_dtype;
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
    if (logical.batch != batch_size) {
        throw std::runtime_error(std::string("Ragged attention tensor '") + tensor_name + "' batch does not match row partitions.");
    }
    return attentionFlopCheckedMul(
        batch_size, logical.sequence_length, "attentionLogicalTokenCapacity");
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
        : logicalAttentionDims(q_dims, attention.q_layout, "q").heads;
    const uint64_t qk_head_dim = query_packed
        ? q_dims.at(2)
        : logicalAttentionDims(q_dims, attention.q_layout, "q").head_dim;
    const uint64_t value_head_dim = query_packed
        ? out_dims.at(2)
        : logicalAttentionDims(out_dims, attention.o_layout, "o").head_dim;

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

// The forward a backward stage differentiates, for its FLOP, shape and runtime-geometry answers: the shared config
// with the given output dtype.
CompiledAttention makeForwardAttentionView(const CompiledAttentionBackward& backward,
                                           DataType output_dtype,
                                           const std::string& debug_suffix = "") {
    CompiledAttention forward;
    static_cast<CompiledAttentionConfig&>(forward) = backward;
    forward.output_dtype = output_dtype;
    forward.debug_name = backward.debug_name + debug_suffix;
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

    // Additive bias is an authored dense score-space tensor. Match the
    // fixed-shape contract by charging its distinct stored payload once;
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
    // structural metadata. Keep the fixed-shape authored-tensor accounting for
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

// The attention shape and FLOP rules: a payload's output dims and FLOPs from its input dims.

static AttentionTensorLogicalDims packedRaggedAttentionDims(const std::vector<uint64_t>& dims,
                                                            uint64_t batch,
                                                            uint64_t maxSequenceLength,
                                                            AttentionTensorLayout layout,
                                                            const char* tensor_name) {
    if (layout != AttentionTensorLayout::BSHD) {
        throw std::runtime_error(std::string("Canonical ragged attention tensor '") + tensor_name +
                                 "' requires BSHD/token-major layout.");
    }
    if (dims.size() != 3 || batch == 0) {
        throw std::runtime_error(std::string("Canonical ragged attention tensor '") + tensor_name +
                                 "' must use packed [T,H,D] storage with a non-zero logical batch.");
    }
    // Packed storage's dims[0] is the whole batch's capacity T; attention's sequence dimension is the per-row maximum.
    const uint64_t semanticSequenceLength = maxSequenceLength;
    if (semanticSequenceLength == 0) {
        throw std::runtime_error(std::string("Packed ragged attention tensor '") + tensor_name +
                                 "' needs its per-row max sequence length (RaggedExpression::scaledDotProductAttention gives it).");
    }
    if (semanticSequenceLength > dims.at(0)) {
        throw std::runtime_error(std::string("Canonical ragged attention tensor '") + tensor_name +
                                 "' has an invalid per-row max sequence length.");
    }
    return {batch, dims.at(1), semanticSequenceLength, dims.at(2)};
}

static bool isAllowedAttentionBiasDims(const std::vector<uint64_t>& dims,
                                           uint64_t batch,
                                           uint64_t heads,
                                           uint64_t query_len,
                                           uint64_t kv_len) {
    return dims.size() == 4 && (dims[0] == 1 || dims[0] == batch) && (dims[1] == 1 || dims[1] == heads) &&
           (dims[2] == query_len || dims[2] == 1) && (dims[3] == kv_len || dims[3] == 1);
}

static std::string attentionBiasShapeDescription(uint64_t batch, uint64_t heads, uint64_t query_len, uint64_t kv_len) {
    return "[1|B,1|Hq,1|Sq,1|Skv] for B/Hq/Sq/Skv=[" + std::to_string(batch) + "," + std::to_string(heads) +
           "," + std::to_string(query_len) + "," + std::to_string(kv_len) + "]";
}

static uint64_t ceilDivPositive(uint64_t numerator, uint64_t denominator) {
    if (numerator == 0 || denominator == 0) {
        throw std::runtime_error("ceilDivPositive requires positive operands.");
    }
    return (numerator + denominator - 1) / denominator;
}

// The [B+1] shapes of a ragged attention's q and kv row partitions: a side's partition input, from the stage inputs at
// `next`, or for a dense side ([B,S,H,D]) the partition the stage builds, [B+1] by the side's tensor.
static std::pair<std::vector<uint64_t>, std::vector<uint64_t>> attentionRowPartitionDims(
    const CompiledAttention& attention, const std::vector<std::vector<uint64_t>>& stage_input_dims, size_t next) {
    const auto partitionDims = [&](bool is_input,
                                   const std::vector<uint64_t>& side_dims,
                                   AttentionTensorLayout layout,
                                   const char* side) -> std::vector<uint64_t> {
        if (is_input) {
            if (stage_input_dims.size() <= next) {
                throw std::runtime_error(std::string("Ragged or mixed attention expected its ") + side + " row partition.");
            }
            return stage_input_dims.at(next++);
        }
        if (side_dims.size() != 4) {
            throw std::runtime_error(std::string("Ragged attention's ") + side +
                                     " side has no row partition, so it must be dense [B,S,H,D].");
        }
        return {logicalAttentionDims(side_dims, layout, side).batch + 1};
    };
    std::vector<uint64_t> q_offsets =
        partitionDims(attention.query_row_partition_is_input, stage_input_dims.at(0), attention.q_layout, "q");
    std::vector<uint64_t> kv_offsets =
        partitionDims(attention.key_value_row_partition_is_input, stage_input_dims.at(1), attention.k_layout, "k");
    return {std::move(q_offsets), std::move(kv_offsets)};
}

static std::vector<uint64_t> resolveAttentionOutputDimsFromInputs(const CompiledAttention& compiled_stage,
                                                                  const std::vector<std::vector<uint64_t>>& stage_input_dims) {
    if (stage_input_dims.size() < 3) {
        throw std::runtime_error("Attention stage expected q/k/v input shapes.");
    }

    if (compiled_stage.use_ragged_offsets) {
        if (compiled_stage.q_layout != AttentionTensorLayout::BSHD || compiled_stage.k_layout != AttentionTensorLayout::BSHD ||
            compiled_stage.v_layout != AttentionTensorLayout::BSHD || compiled_stage.o_layout != AttentionTensorLayout::BSHD) {
            throw std::runtime_error("Ragged or mixed attention requires token-major BSHD layouts.");
        }
        const auto& q = stage_input_dims.at(0);
        const auto& k = stage_input_dims.at(1);
        const auto& v = stage_input_dims.at(2);
        const bool queryRagged = q.size() == 3;
        const bool keyValueRagged = k.size() == 3;
        if ((q.size() != 3 && q.size() != 4) || (k.size() != 3 && k.size() != 4) ||
            (v.size() == 3) != keyValueRagged || (v.size() != 3 && v.size() != 4)) {
            throw std::runtime_error(
                "Ragged or mixed attention requires Q and O to share one sequence domain and K/V to share the other.");
        }

        size_t nextOptional = 3;
        if (compiled_stage.use_bias) ++nextOptional;
        if (compiled_stage.use_padding_mask) nextOptional += 2;
        const auto [qOffsets, kvOffsets] = attentionRowPartitionDims(compiled_stage, stage_input_dims, nextOptional);
        if (qOffsets.size() != 1 || qOffsets.at(0) < 2) {
            throw std::runtime_error("Attention ragged q_offsets shape must be [B + 1].");
        }
        if (kvOffsets.size() != 1 || kvOffsets.at(0) < 2) {
            throw std::runtime_error("Attention ragged kv_offsets shape must be [B + 1].");
        }

        // A rank-4 sequence domain carries an explicit batch dimension even when the
        // direct Expression API uses ragged offsets to pack its valid tokens at the
        // front of BSHD storage.  Validate each row partition against that known batch
        // before comparing the two partitions with each other.  Otherwise a malformed
        // q_offsets tensor can be reported as a cross-domain batch mismatch instead of
        // the more useful q_offsets [B + 1] contract violation.
        std::optional<uint64_t> knownBatch;
        if (q.size() == 4) {
            knownBatch = logicalAttentionDims(q, compiled_stage.q_layout, "q").batch;
        }
        if (k.size() == 4) {
            const uint64_t keyValueBatch = logicalAttentionDims(k, compiled_stage.k_layout, "k").batch;
            if (knownBatch.has_value() && knownBatch.value() != keyValueBatch) {
                throw std::runtime_error(
                    "Ragged or mixed attention query and key/value row partitions must describe the same batch size.");
            }
            knownBatch = keyValueBatch;
        }
        if (knownBatch.has_value()) {
            if (qOffsets.at(0) != knownBatch.value() + 1) {
                throw std::runtime_error("Attention ragged q_offsets shape must be [B + 1].");
            }
            if (kvOffsets.at(0) != knownBatch.value() + 1) {
                throw std::runtime_error("Attention ragged kv_offsets shape must be [B + 1].");
            }
        }
        if (qOffsets.at(0) != kvOffsets.at(0)) {
            throw std::runtime_error("Ragged or mixed attention query and key/value row partitions must describe the same batch size.");
        }
        const uint64_t batch = qOffsets.at(0) - 1;

        uint64_t queryExtent = 0;
        uint64_t queryHeads = 0;
        uint64_t qkDim = 0;
        if (queryRagged) {
            queryExtent = q.at(0);
            queryHeads = q.at(1);
            qkDim = q.at(2);
        } else {
            const AttentionTensorLogicalDims qLogical = logicalAttentionDims(q, compiled_stage.q_layout, "q");
            if (qLogical.batch != batch) {
                throw std::runtime_error("Dense query batch must match the mixed-attention row-partition batch.");
            }
            queryExtent = qLogical.sequence_length;
            queryHeads = qLogical.heads;
            qkDim = qLogical.head_dim;
        }

        uint64_t kvExtent = 0;
        uint64_t kvHeads = 0;
        uint64_t kDim = 0;
        uint64_t valueDim = 0;
        if (keyValueRagged) {
            if (k.at(0) != v.at(0) || k.at(1) != v.at(1)) {
                throw std::runtime_error("Ragged K/V packed token capacities and head counts must match.");
            }
            kvExtent = k.at(0);
            kvHeads = k.at(1);
            kDim = k.at(2);
            valueDim = v.at(2);
        } else {
            const AttentionTensorLogicalDims kLogical = logicalAttentionDims(k, compiled_stage.k_layout, "k");
            const AttentionTensorLogicalDims vLogical = logicalAttentionDims(v, compiled_stage.v_layout, "v");
            if (kLogical.batch != batch || vLogical.batch != batch) {
                throw std::runtime_error("Dense K/V batch must match the mixed-attention row-partition batch.");
            }
            if (kLogical.sequence_length != vLogical.sequence_length || kLogical.heads != vLogical.heads) {
                throw std::runtime_error("Dense K/V sequence lengths and head counts must match.");
            }
            kvExtent = kLogical.sequence_length;
            kvHeads = kLogical.heads;
            kDim = kLogical.head_dim;
            valueDim = vLogical.head_dim;
        }

        if (queryExtent == 0 || kvExtent == 0 || queryHeads == 0 || kvHeads == 0 || qkDim == 0 || valueDim == 0) {
            throw std::runtime_error("Ragged or mixed attention q/k/v dimensions must be non-zero.");
        }
        if (queryHeads % kvHeads != 0) {
            throw std::runtime_error("Attention query heads must be an integer multiple of key/value heads for MHA/MQA/GQA.");
        }
        if (qkDim != kDim) {
            throw std::runtime_error("Attention q/k head dimensions must match.");
        }
        if (compiled_stage.use_bias) {
            // Score-space bias is [1|B, 1|Hq, 1|Sq, 1|Skv]. A packed side's extent is its token capacity, so its S is
            // the per-row maximum the node carries.
            const uint64_t biasQueryLength =
                queryRagged ? packedRaggedAttentionDims(q, batch, compiled_stage.ragged_query_max_sequence_length, compiled_stage.q_layout, "q")
                                  .sequence_length
                            : queryExtent;
            const uint64_t biasKeyValueLength =
                keyValueRagged
                    ? packedRaggedAttentionDims(k, batch, compiled_stage.ragged_kv_max_sequence_length, compiled_stage.k_layout, "k")
                          .sequence_length
                    : kvExtent;
            const auto& biasDims = stage_input_dims.at(3);
            if (!isAllowedAttentionBiasDims(biasDims, batch, queryHeads, biasQueryLength, biasKeyValueLength)) {
                throw std::runtime_error("Attention additive bias must have shape " +
                                         attentionBiasShapeDescription(batch, queryHeads, biasQueryLength, biasKeyValueLength) +
                                         ".");
            }
        }
        if (compiled_stage.use_paged_kv_cache) {
            throw std::runtime_error("Ragged or mixed attention cannot use paged KV cache.");
        }
        return queryRagged ? std::vector<uint64_t>{queryExtent, queryHeads, valueDim}
                           : thorAttentionDims(compiled_stage.o_layout, batch, queryHeads, queryExtent, valueDim);
    }

    const AttentionTensorLogicalDims q_dims = logicalAttentionDims(stage_input_dims.at(0), compiled_stage.q_layout, "q");
    const AttentionTensorLogicalDims k_dims = logicalAttentionDims(stage_input_dims.at(1), compiled_stage.k_layout, "k");
    const AttentionTensorLogicalDims v_dims = logicalAttentionDims(stage_input_dims.at(2), compiled_stage.v_layout, "v");

    const uint64_t batch = q_dims.batch;
    const uint64_t query_heads = q_dims.heads;
    const uint64_t query_len = q_dims.sequence_length;
    const uint64_t qk_dim = q_dims.head_dim;
    const uint64_t kv_batch_or_blocks = k_dims.batch;
    const uint64_t kv_heads = k_dims.heads;
    const uint64_t kv_len_or_block = k_dims.sequence_length;
    const uint64_t k_dim = k_dims.head_dim;
    const uint64_t v_batch_or_blocks = v_dims.batch;
    const uint64_t v_heads = v_dims.heads;
    const uint64_t v_len_or_block = v_dims.sequence_length;
    const uint64_t v_dim = v_dims.head_dim;

    if (!compiled_stage.use_paged_kv_cache && (batch != kv_batch_or_blocks || batch != v_batch_or_blocks)) {
        throw std::runtime_error("Attention q/k/v batch dimensions must match.");
    }
    if (kv_heads != v_heads) {
        throw std::runtime_error("Attention k/v head counts must match.");
    }
    if (query_heads % kv_heads != 0) {
        throw std::runtime_error("Attention query heads must be an integer multiple of key/value heads for MHA/MQA/GQA.");
    }
    if (!compiled_stage.use_paged_kv_cache && kv_len_or_block != v_len_or_block) {
        throw std::runtime_error("Attention k/v sequence lengths must match.");
    }
    if (qk_dim != k_dim) {
        throw std::runtime_error("Attention q/k head dimensions must match.");
    }
    if (kv_len_or_block == 0 || v_len_or_block == 0 || query_len == 0 || qk_dim == 0 || v_dim == 0) {
        throw std::runtime_error("Attention q/k/v dimensions must be non-zero.");
    }
    if (compiled_stage.use_paged_kv_cache && compiled_stage.paged_kv_max_sequence_length <= 0) {
        throw std::runtime_error("Attention paged KV max sequence length must be positive.");
    }
    const uint64_t kv_len =
        compiled_stage.use_paged_kv_cache ? static_cast<uint64_t>(compiled_stage.paged_kv_max_sequence_length) : kv_len_or_block;
    size_t next_optional_idx = 3;
    if (compiled_stage.use_bias) {
        if (stage_input_dims.size() <= next_optional_idx) {
            throw std::runtime_error("Attention stage with additive bias expected a bias input shape.");
        }
        if (!isAllowedAttentionBiasDims(stage_input_dims.at(next_optional_idx), batch, query_heads, query_len, kv_len)) {
            throw std::runtime_error("Attention additive bias must have shape " +
                                     attentionBiasShapeDescription(batch, query_heads, query_len, kv_len) + ".");
        }
        ++next_optional_idx;
    }
    if (compiled_stage.use_padding_mask) {
        if (stage_input_dims.size() <= next_optional_idx + 1) {
            throw std::runtime_error("Attention stage with padding mask expected q_seq_len and kv_seq_len input shapes.");
        }
        const std::vector<uint64_t> expected_seq_dims{batch};
        if (stage_input_dims.at(next_optional_idx) != expected_seq_dims ||
            stage_input_dims.at(next_optional_idx + 1) != expected_seq_dims) {
            throw std::runtime_error("Attention padding-mask sequence lengths must have shape [B].");
        }
        next_optional_idx += 2;
    }
    if (compiled_stage.use_ragged_offsets) {
        if (stage_input_dims.size() <= next_optional_idx + 1) {
            throw std::runtime_error("Attention stage with ragged offsets expected q_ragged_offsets and kv_ragged_offsets input shapes.");
        }
        const std::vector<uint64_t> expected_offset_dims{batch + 1};
        if (stage_input_dims.at(next_optional_idx) != expected_offset_dims) {
            throw std::runtime_error("Attention ragged q_offsets shape must be [B + 1].");
        }
        if (stage_input_dims.at(next_optional_idx + 1) != expected_offset_dims) {
            throw std::runtime_error("Attention ragged kv_offsets shape must be [B + 1].");
        }
        next_optional_idx += 2;
    }
    if (compiled_stage.use_paged_kv_cache) {
        if (!compiled_stage.use_padding_mask) {
            throw std::runtime_error("Attention paged KV cache requires q_seq_len and kv_seq_len inputs.");
        }
        if (stage_input_dims.size() <= next_optional_idx + 1) {
            throw std::runtime_error("Attention stage with paged KV cache expected page_table_k and page_table_v input shapes.");
        }
        const std::vector<uint64_t> expected_page_table_k_dims{batch, 1, ceilDivPositive(kv_len, kv_len_or_block), 1};
        const std::vector<uint64_t> expected_page_table_v_dims{batch, 1, ceilDivPositive(kv_len, v_len_or_block), 1};
        if (stage_input_dims.at(next_optional_idx) != expected_page_table_k_dims) {
            throw std::runtime_error("Attention paged KV page_table_k shape must be [B,1,ceil(Skv/block_k),1].");
        }
        if (stage_input_dims.at(next_optional_idx + 1) != expected_page_table_v_dims) {
            throw std::runtime_error("Attention paged KV page_table_v shape must be [B,1,ceil(Skv/block_v),1].");
        }
        next_optional_idx += 2;
    }

    return thorAttentionDims(compiled_stage.o_layout, batch, query_heads, query_len, v_dim);
}

static std::vector<uint64_t> resolveAttentionBackwardOutputDimsFromInputs(const CompiledAttentionBackward& compiled_stage,
                                                                          const std::vector<std::vector<uint64_t>>& stage_input_dims,
                                                                          ExprOp output_op) {
    if (stage_input_dims.size() < 4) {
        throw std::runtime_error("Attention-backward stage expected q/k/v/dO input shapes.");
    }

    std::vector<std::vector<uint64_t>> forward_input_dims{stage_input_dims.at(0), stage_input_dims.at(1), stage_input_dims.at(2)};
    if (compiled_stage.use_bias && stage_input_dims.size() >= 5) {
        forward_input_dims.push_back(stage_input_dims.at(4));
    }
    size_t next_optional_idx = 4 + (compiled_stage.use_bias ? 1 : 0);
    if (compiled_stage.use_padding_mask) {
        if (stage_input_dims.size() <= next_optional_idx + 1) {
            throw std::runtime_error("Attention-backward stage with padding mask expected q_seq_len and kv_seq_len input shapes.");
        }
        forward_input_dims.push_back(stage_input_dims.at(next_optional_idx));
        forward_input_dims.push_back(stage_input_dims.at(next_optional_idx + 1));
        next_optional_idx += 2;
    }
    if (compiled_stage.use_ragged_offsets) {
        const size_t partition_inputs = compiled_stage.raggedOffsetsInputCount();
        if (stage_input_dims.size() < next_optional_idx + partition_inputs) {
            throw std::runtime_error("Attention-backward stage with ragged offsets expected its row-partition input shapes.");
        }
        for (size_t i = 0; i < partition_inputs; ++i) {
            forward_input_dims.push_back(stage_input_dims.at(next_optional_idx++));
        }
    }
    const std::vector<uint64_t> forward_out_dims =
        resolveAttentionOutputDimsFromInputs(makeForwardAttentionView(compiled_stage, compiled_stage.dQ_dtype), forward_input_dims);

    const auto& dO_dims = stage_input_dims.at(3);
    if (dO_dims != forward_out_dims) {
        throw std::runtime_error("Attention-backward dO shape must match the corresponding forward attention output shape.");
    }

    switch (output_op) {
        case ExprOp::ATTENTION_BACKWARD_Q:
            return stage_input_dims.at(0);
        case ExprOp::ATTENTION_BACKWARD_K:
            return stage_input_dims.at(1);
        case ExprOp::ATTENTION_BACKWARD_V:
            return stage_input_dims.at(2);
        case ExprOp::ATTENTION_BACKWARD_BIAS: {
            if (!compiled_stage.use_bias) {
                throw std::runtime_error("Attention-backward dBias output requested for an unbiased attention stage.");
            }
            const AttentionTensorLogicalDims qLogical = logicalAttentionDims(stage_input_dims.at(0), compiled_stage.q_layout, "q");
            const AttentionTensorLogicalDims kLogical = logicalAttentionDims(stage_input_dims.at(1), compiled_stage.k_layout, "k");
            return {qLogical.batch, qLogical.heads, qLogical.sequence_length, kLogical.sequence_length};
        }
        default:
            throw std::runtime_error("Attention-backward output shape requested for non-attention-backward op.");
    }
}

static uint64_t computeAttentionStageFlops(const CompiledAttention& attention, const std::vector<std::vector<uint64_t>>& stage_input_dims) {
    const std::vector<uint64_t> out_dims = resolveAttentionOutputDimsFromInputs(attention, stage_input_dims);
    const auto& q_dims = stage_input_dims.at(0);
    const auto& k_dims = stage_input_dims.at(1);
    const auto& v_dims = stage_input_dims.at(2);

    uint64_t scores = 0;
    uint64_t qk_dim = 0;
    uint64_t value_dim = 0;
    if (attention.use_ragged_offsets) {
        size_t nextOptional = 3;
        if (attention.use_bias) ++nextOptional;
        if (attention.use_padding_mask) nextOptional += 2;
        const auto [qOffsets, kvOffsets] = attentionRowPartitionDims(attention, stage_input_dims, nextOptional);
        if (qOffsets.size() != 1 || qOffsets.at(0) < 2 || kvOffsets != qOffsets) {
            throw std::runtime_error("Attention FLOP accounting requires matching q/kv row partitions with shape [B+1].");
        }
        const uint64_t batch = qOffsets.at(0) - 1;
        const bool queryRagged = q_dims.size() == 3;
        const bool keyValueRagged = k_dims.size() == 3;
        const AttentionTensorLogicalDims qLogical = queryRagged
            ? packedRaggedAttentionDims(q_dims,
                                        batch,
                                        attention.ragged_query_max_sequence_length,
                                        attention.q_layout,
                                        "q")
            : logicalAttentionDims(q_dims, attention.q_layout, "q");
        const AttentionTensorLogicalDims kLogical = keyValueRagged
            ? packedRaggedAttentionDims(k_dims,
                                        batch,
                                        attention.ragged_kv_max_sequence_length,
                                        attention.k_layout,
                                        "k")
            : logicalAttentionDims(k_dims, attention.k_layout, "k");
        const AttentionTensorLogicalDims vLogical = keyValueRagged
            ? packedRaggedAttentionDims(v_dims,
                                        batch,
                                        attention.ragged_kv_max_sequence_length,
                                        attention.v_layout,
                                        "v")
            : logicalAttentionDims(v_dims, attention.v_layout, "v");

        scores = checkedMulU64(batch, qLogical.heads, "computeAttentionStageFlops");
        scores = checkedMulU64(scores, qLogical.sequence_length, "computeAttentionStageFlops");
        scores = checkedMulU64(scores, kLogical.sequence_length, "computeAttentionStageFlops");
        qk_dim = qLogical.head_dim;
        value_dim = vLogical.head_dim;
    } else {
        const uint64_t batch = out_dims.at(0);
        const uint64_t query_heads = out_dims.at(1);
        const uint64_t query_len = out_dims.at(2);
        value_dim = out_dims.at(3);
        const uint64_t key_len = k_dims.at(2);
        qk_dim = q_dims.at(3);

        scores = checkedMulU64(batch, query_heads, "computeAttentionStageFlops");
        scores = checkedMulU64(scores, query_len, "computeAttentionStageFlops");
        scores = checkedMulU64(scores, key_len, "computeAttentionStageFlops");
    }

    uint64_t qk_flops = checkedMulU64(scores, qk_dim, "computeAttentionStageFlops");
    qk_flops = checkedMulU64(qk_flops, 2, "computeAttentionStageFlops");

    uint64_t pv_flops = checkedMulU64(scores, value_dim, "computeAttentionStageFlops");
    pv_flops = checkedMulU64(pv_flops, 2, "computeAttentionStageFlops");

    // Approximate softmax/masking/scale work separately from the two dense attention products.
    const uint64_t softmax_flops = checkedMulU64(scores, 5, "computeAttentionStageFlops");
    return checkedAddU64(checkedAddU64(qk_flops, pv_flops, "computeAttentionStageFlops"), softmax_flops, "computeAttentionStageFlops");
}

static uint64_t computeAttentionBackwardStageFlops(const CompiledAttentionBackward& attention_backward,
                                                   const std::vector<std::vector<uint64_t>>& stage_input_dims) {
    std::vector<std::vector<uint64_t>> forward_input_dims{stage_input_dims.at(0), stage_input_dims.at(1), stage_input_dims.at(2)};
    size_t next_optional_idx = 4;  // q, k, v, dO are always present in the backward stage input list.
    if (attention_backward.use_bias) {
        if (stage_input_dims.size() <= next_optional_idx) {
            throw std::runtime_error("AttentionBackward FLOP accounting expected q/k/v/dO/bias input dims for biased attention.");
        }
        forward_input_dims.push_back(stage_input_dims.at(next_optional_idx++));
    }
    if (attention_backward.use_padding_mask) {
        if (stage_input_dims.size() <= next_optional_idx + 1) {
            throw std::runtime_error(
                "AttentionBackward FLOP accounting expected q/k/v/dO plus q/kv sequence length input dims for padding-mask attention.");
        }
        forward_input_dims.push_back(stage_input_dims.at(next_optional_idx++));
        forward_input_dims.push_back(stage_input_dims.at(next_optional_idx++));
    }
    if (attention_backward.use_ragged_offsets) {
        const size_t partition_inputs = attention_backward.raggedOffsetsInputCount();
        if (stage_input_dims.size() < next_optional_idx + partition_inputs) {
            throw std::runtime_error(
                "AttentionBackward FLOP accounting expected q/k/v/dO plus the ragged row-partition input dims.");
        }
        for (size_t i = 0; i < partition_inputs; ++i) {
            forward_input_dims.push_back(stage_input_dims.at(next_optional_idx++));
        }
    }
    if (attention_backward.dropout_probability > 0.0f) {
        if (stage_input_dims.size() <= next_optional_idx + 1) {
            throw std::runtime_error(
                "AttentionBackward FLOP accounting expected q/k/v/dO plus dropout seed/offset input dims for dropout attention.");
        }
        next_optional_idx += 2;
    }
    const uint64_t forward =
        computeAttentionStageFlops(makeForwardAttentionView(attention_backward, attention_backward.dQ_dtype), forward_input_dims);
    // cuDNN backward internally does the reverse softmax path plus three dense-gradient products.
    return checkedMulU64(forward, 4, "computeAttentionBackwardStageFlops");
}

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

    // The prepared plan (forward_plan) holds the descriptor, built and checked once at stamp: it describes each tensor's
    // layout (BSHD as permuted BHSD strides), and the tensors go to cuDNN as they are.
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
        if (!forward_plan.has_value() || !forward_plan->descriptor().generateStats) {
            throw std::runtime_error("StampedAttention retains its forward state but its plan was prepared without stats.");
        }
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
            !kv_ragged_offsets_tensor.has_value()) {
            return false;
        }
        // A partition input must be the same tensor. A stage-built one (a dense side's, which the config match below
        // requires of both) is the same partition when the dense side is the same tensor, even when another plan built
        // it.
        if ((compiled_attention->query_row_partition_is_input &&
             !tensorMatches(q_ragged_offsets.value(), q_ragged_offsets_tensor.value())) ||
            (compiled_attention->key_value_row_partition_is_input &&
             !tensorMatches(kv_ragged_offsets.value(), kv_ragged_offsets_tensor.value()))) {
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
            makeForwardAttentionView(*compiled_attention_backward, dO.getDataType());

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
            makeForwardAttentionView(*compiled_attention_backward, dO.getDataType());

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
            makeForwardAttentionView(*compiled_attention_backward, dO.getDataType());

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

// The cuDNN [1,1,1,1] tensor for a tensor-or-tensor-runtime-scalar input. A scalar binding must be its own
// one-element allocation (byte offset 0): cuDNN gets a real Thor tensor, never a view into a larger buffer.
static Tensor runtimeInputCudnnScalarTensor(const RuntimeInputValue& value, const char* label) {
    if (runtimeInputIsTensor(value)) {
        return runtimeInputTensor(value);
    }
    if (!std::holds_alternative<TensorScalarBinding>(value)) {
        throw std::runtime_error(std::string("Expected tensor or tensor-runtime-scalar runtime input for ") + label + ".");
    }

    const TensorScalarBinding& binding = std::get<TensorScalarBinding>(value);
    if (!binding.buffer.isInitialized()) {
        throw std::runtime_error(std::string("Tensor-runtime-scalar buffer is not initialized for ") + label + ".");
    }
    if (binding.buffer.getDataType() != binding.sourceDType) {
        throw std::runtime_error(std::string("Tensor-runtime-scalar binding for ") + label +
                                 " must use a backing buffer with the same dtype as the scalar source dtype.");
    }
    if (binding.byteOffset != 0 || binding.buffer.getTotalNumElements() != 1) {
        throw std::runtime_error(std::string("Tensor-runtime-scalar binding for ") + label +
                                 " must be a one-element tensor of its own (byte offset 0): cuDNN takes it as a tensor.");
    }

    Tensor scalar = binding.buffer;
    scalar.reshape({1, 1, 1, 1});
    return scalar;
}

DataType CompiledAttention::stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const {
    (void)stage;
    (void)output_idx;
    return output_dtype;
}

DataType CompiledAttentionBackward::stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const {
    if (stage.outputs.at(output_idx).local_node_idx >= stage.expr.nodes.size()) {
        throw std::runtime_error("Attention-backward output node index out of range while resolving dtype.");
    }
    return outputDTypeFor(stage.expr.nodes.at(stage.outputs.at(output_idx).local_node_idx).op);
}

uint64_t CompiledAttention::stageFlops(const CompiledExecutionStage& stage,
                                       const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    return computeAttentionStageFlops(*this, stage_input_dims);
}

uint64_t CompiledAttentionBackward::stageFlops(const CompiledExecutionStage& stage,
                                               const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    return computeAttentionBackwardStageFlops(*this, stage_input_dims);
}

uint64_t CompiledAttention::stageLogicalBytes(StageLogicalByteTally& tally) const {
    // q/k/v and optional bias are semantic tensor operands. Sequence
    // lengths, page tables, and dropout RNG carriers are structural
    // control metadata and intentionally excluded. FP8 scale/descale
    // and amax tensors are numerical operands/results, so each counts
    // one logical tensor movement.
    tally.addInput(0);
    tally.addInput(1);
    tally.addInput(2);
    size_t next = 3;
    if (use_bias) {
        tally.addInput(next++);
    }
    if (use_padding_mask) {
        next += 2;
    }
    if (use_paged_kv_cache) {
        next += 2;
    }
    if (dropout_probability > 0.0f) {
        next += 2;
    }
    if (use_fp8_forward_scaling) {
        for (size_t i = 0; i < 8; ++i) {
            tally.addInput(next++);
        }
    }
    if (next != tally.stage_input_dims.size()) {
        throw std::runtime_error("Attention logical byte accounting input contract mismatch.");
    }
    tally.addAllOutputs();
    return tally.total;
}

uint64_t CompiledAttentionBackward::stageLogicalBytes(StageLogicalByteTally& tally) const {
    // q/k/v/dO and optional bias are the semantic data operands.
    // Sequence-length and dropout RNG carriers are structural metadata;
    // retained cuDNN forward statistics are implementation state.
    tally.addInput(0);
    tally.addInput(1);
    tally.addInput(2);
    tally.addInput(3);
    size_t next = 4;
    if (use_bias) {
        tally.addInput(next++);
    }
    if (use_padding_mask) {
        next += 2;
    }
    if (dropout_probability > 0.0f) {
        next += 2;
    }
    if (next != tally.stage_input_dims.size()) {
        throw std::runtime_error("Attention-backward logical byte accounting input contract mismatch.");
    }
    tally.addAllOutputs();
    return tally.total;
}

std::vector<uint64_t> CompiledAttention::stageOutputDims(const CompiledExecutionStage& stage,
                                                         size_t output_idx,
                                                         const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    (void)stage;
    (void)output_idx;
    return resolveAttentionOutputDimsFromInputs(*this, stage_input_dims);
}

std::vector<uint64_t> CompiledAttentionBackward::stageOutputDims(const CompiledExecutionStage& stage,
                                                                 size_t output_idx,
                                                                 const std::vector<std::vector<uint64_t>>& stage_input_dims) const {
    if (stage.outputs[output_idx].local_node_idx >= stage.expr.nodes.size()) {
        throw std::runtime_error("resolveOutputDimsForStageOutput attention-backward output node index out of range.");
    }
    return resolveAttentionBackwardOutputDimsFromInputs(
        *this, stage_input_dims, stage.expr.nodes[stage.outputs[output_idx].local_node_idx].op);
}

void CompiledAttention::checkStageArity(const CompiledExecutionStage& stage) const {
    if (stage.outputs.size() != 1) {
        throw std::runtime_error("Attention stage expected exactly one output.");
    }
}

Tensor FusedEquation::StampContext::stageBuiltAttentionRowPartition(const Tensor& dense_side,
                                                                   AttentionTensorLayout layout,
                                                                   DataType offsets_dtype) {
    if (!isCanonicalRowPartitionOffsetDataType(offsets_dtype)) {
        throw std::runtime_error("A stage-built attention row partition must be UINT32 or UINT64.");
    }
    const AttentionTensorLogicalDims dims = logicalAttentionDims(dense_side.getDimensions(), layout, "dense side");
    const uint64_t batch = dims.batch;
    const uint64_t sequence_length = dims.sequence_length;
    if (batch == 0 || sequence_length == 0) {
        throw std::runtime_error("A stage-built attention row partition needs a non-zero batch and sequence length.");
    }
    if (sequence_length > std::numeric_limits<uint64_t>::max() / batch ||
        (offsets_dtype == DataType::UINT32 && batch * sequence_length > std::numeric_limits<uint32_t>::max())) {
        throw std::runtime_error("A stage-built attention row partition's B * S exceeds its offsets dtype.");
    }
    const TensorPlacement placement = dense_side.getPlacement();
    const auto key = std::make_tuple(static_cast<int32_t>(placement.getDeviceNum()), offsets_dtype, batch, sequence_length);
    if (const auto it = stage_built_attention_row_partitions.find(key); it != stage_built_attention_row_partitions.end()) {
        return it->second;
    }

    std::vector<uint64_t> host_offsets(batch + 1);
    for (uint64_t row = 0; row <= batch; ++row) {
        host_offsets[row] = row * sequence_length;
    }
    Tensor host(TensorPlacement(TensorPlacement::MemDevices::CPU), TensorDescriptor(offsets_dtype, {batch + 1}));
    for (uint64_t row = 0; row <= batch; ++row) {
        if (offsets_dtype == DataType::UINT32) {
            static_cast<uint32_t*>(host.getMemPtr())[row] = static_cast<uint32_t>(host_offsets[row]);
        } else {
            static_cast<uint64_t*>(host.getMemPtr())[row] = host_offsets[row];
        }
    }
    Tensor device(placement, TensorDescriptor(offsets_dtype, {batch + 1}));
    Stream copy_stream = stream;
    device.copyFromAsync(host, copy_stream);
    // The partition is made once, while stamping; finish the small copy before its host source goes.
    copy_stream.synchronize();
    RowPartitionRuntime(device, RowPartitionDescriptor(batch, batch * sequence_length, offsets_dtype, sequence_length))
        .setHostOffsets(std::move(host_offsets));
    stage_built_attention_row_partitions.emplace(key, device);
    return device;
}

std::pair<Tensor, Tensor> FusedEquation::StampContext::attentionRowPartitions(const std::vector<RuntimeInputValue>& stage_inputs,
                                                                              size_t& next,
                                                                              bool query_partition_is_input,
                                                                              bool key_value_partition_is_input,
                                                                              const Tensor& q,
                                                                              const Tensor& k,
                                                                              AttentionTensorLayout q_layout,
                                                                              AttentionTensorLayout k_layout) {
    if (!query_partition_is_input && !key_value_partition_is_input) {
        throw std::runtime_error("Ragged attention needs a q or kv row partition input.");
    }
    std::optional<Tensor> query_partition;
    std::optional<Tensor> key_value_partition;
    if (query_partition_is_input) {
        query_partition = runtimeInputTensor(stage_inputs.at(next++));
    }
    if (key_value_partition_is_input) {
        key_value_partition = runtimeInputTensor(stage_inputs.at(next++));
    }
    // A dense side's partition takes the dtype of the other side's.
    if (!query_partition.has_value()) {
        query_partition = stageBuiltAttentionRowPartition(q, q_layout, key_value_partition->getDataType());
    }
    if (!key_value_partition.has_value()) {
        key_value_partition = stageBuiltAttentionRowPartition(k, k_layout, query_partition->getDataType());
    }
    return {query_partition.value(), key_value_partition.value()};
}

void FusedEquation::StampContext::stampAttentionStage(const CompiledExecutionStage& stage,
                                                      std::vector<RuntimeInputValue>& stageInputs,
                                                      std::vector<uint32_t>& dependency_stage_indices,
                                                      uint64_t stage_flops,
                                                      uint64_t logical_stage_bytes) {
    if (!stage.attention) {
        throw std::runtime_error("Attention stage missing compiled payload.");
    }
    const size_t expected_attention_stage_inputs =
        3 + (stage.attention->use_bias ? 1 : 0) + (stage.attention->use_padding_mask ? 2 : 0) +
        stage.attention->raggedOffsetsInputCount() + (stage.attention->use_paged_kv_cache ? 2 : 0) +
        (stage.attention->dropout_probability > 0.0f ? 2 : 0) + (stage.attention->use_fp8_forward_scaling ? 8 : 0);
    if (stageInputs.size() != expected_attention_stage_inputs) {
        throw std::runtime_error(
            "Attention stage input count mismatch for q/k/v plus optional bias, optional q/kv sequence lengths, optional "
            "ragged offsets, optional paged-KV page tables, optional dropout seed/offset, and optional FP8 scale/descale/amax tensors.");
    }
    if (stage.outputs.size() != 1) {
        throw std::runtime_error("Attention stage expects exactly one output.");
    }
    Tensor qTensor = runtimeInputTensor(stageInputs[0]);
    Tensor kTensor = runtimeInputTensor(stageInputs[1]);
    Tensor vTensor = runtimeInputTensor(stageInputs[2]);
    size_t next_attention_input = 3;
    std::optional<Tensor> biasTensor = std::nullopt;
    if (stage.attention->use_bias) {
        biasTensor = runtimeInputTensor(stageInputs[next_attention_input++]);
    }
    std::optional<Tensor> seqLenQTensor = std::nullopt;
    std::optional<Tensor> seqLenKvTensor = std::nullopt;
    if (stage.attention->use_padding_mask) {
        seqLenQTensor = runtimeInputTensor(stageInputs[next_attention_input++]);
        seqLenKvTensor = runtimeInputTensor(stageInputs[next_attention_input++]);
    }
    std::optional<Tensor> qRaggedOffsetsTensor = std::nullopt;
    std::optional<Tensor> kvRaggedOffsetsTensor = std::nullopt;
    if (stage.attention->use_ragged_offsets) {
        std::tie(qRaggedOffsetsTensor, kvRaggedOffsetsTensor) = attentionRowPartitions(stageInputs,
                                                                                       next_attention_input,
                                                                                       stage.attention->query_row_partition_is_input,
                                                                                       stage.attention->key_value_row_partition_is_input,
                                                                                       qTensor,
                                                                                       kTensor,
                                                                                       stage.attention->q_layout,
                                                                                       stage.attention->k_layout);
    }
    std::optional<Tensor> pageTableKTensor = std::nullopt;
    std::optional<Tensor> pageTableVTensor = std::nullopt;
    if (stage.attention->use_paged_kv_cache) {
        pageTableKTensor = runtimeInputTensor(stageInputs[next_attention_input++]);
        pageTableVTensor = runtimeInputTensor(stageInputs[next_attention_input++]);
    }
    std::optional<Tensor> dropoutSeedTensor = std::nullopt;
    std::optional<Tensor> dropoutOffsetTensor = std::nullopt;
    if (stage.attention->dropout_probability > 0.0f) {
        dropoutSeedTensor = runtimeInputCudnnScalarTensor(stageInputs[next_attention_input++], "attention dropout seed");
        dropoutOffsetTensor = runtimeInputCudnnScalarTensor(stageInputs[next_attention_input++], "attention dropout offset");
    }
    std::optional<Tensor> descaleQTensor = std::nullopt;
    std::optional<Tensor> descaleKTensor = std::nullopt;
    std::optional<Tensor> descaleVTensor = std::nullopt;
    std::optional<Tensor> descaleSTensor = std::nullopt;
    std::optional<Tensor> scaleSTensor = std::nullopt;
    std::optional<Tensor> scaleOTensor = std::nullopt;
    std::optional<Tensor> amaxSTensor = std::nullopt;
    std::optional<Tensor> amaxOTensor = std::nullopt;
    if (stage.attention->use_fp8_forward_scaling) {
        descaleQTensor = runtimeInputTensor(stageInputs[next_attention_input++]);
        descaleKTensor = runtimeInputTensor(stageInputs[next_attention_input++]);
        descaleVTensor = runtimeInputTensor(stageInputs[next_attention_input++]);
        descaleSTensor = runtimeInputTensor(stageInputs[next_attention_input++]);
        scaleSTensor = runtimeInputTensor(stageInputs[next_attention_input++]);
        scaleOTensor = runtimeInputTensor(stageInputs[next_attention_input++]);
        amaxSTensor = runtimeInputTensor(stageInputs[next_attention_input++]);
        amaxOTensor = runtimeInputTensor(stageInputs[next_attention_input++]);
    }
    const CompiledStageOutput& stageOutput = stage.outputs[0];
    const std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, 0, stageInputs);
    const std::optional<Tensor> preallocated = preallocatedForStageOutput(stageOutput, output_dims);
    std::shared_ptr<AttentionForwardState> forwardState = std::make_shared<AttentionForwardState>();
    std::shared_ptr<StampedAttention> stampedAttention = equation.stampAttention(stage.attention,
                                                                        qTensor,
                                                                        kTensor,
                                                                        vTensor,
                                                                        biasTensor,
                                                                        seqLenQTensor,
                                                                        seqLenKvTensor,
                                                                        qRaggedOffsetsTensor,
                                                                        kvRaggedOffsetsTensor,
                                                                        pageTableKTensor,
                                                                        pageTableVTensor,
                                                                        dropoutSeedTensor,
                                                                        dropoutOffsetTensor,
                                                                        descaleQTensor,
                                                                        descaleKTensor,
                                                                        descaleVTensor,
                                                                        descaleSTensor,
                                                                        scaleSTensor,
                                                                        scaleOTensor,
                                                                        amaxSTensor,
                                                                        amaxOTensor,
                                                                        preallocated,
                                                                        stream,
                                                                        forwardState);
    Tensor outputTensor = stampedAttention->getOutputTensor();
    if (outputTensor.getDimensions() != output_dims) {
        throw std::runtime_error("Stamped attention output tensor dimensions are incompatible with the staged output shape.");
    }
    values[stageOutput.value_id] = outputTensor;
    const uint32_t attention_stage_idx = static_cast<uint32_t>(stampedStages.size());
    producer_stage_by_value_id[stageOutput.value_id] = attention_stage_idx;
    attention_forward_state_by_stage_idx[attention_stage_idx] = std::move(forwardState);
    stampedStages.emplace_back(stampedAttention, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
}

void CompiledAttention::stampStage(StageStampRequest& request) const {
    request.context.stampAttentionStage(request.stage,
                                        request.stage_inputs,
                                        request.dependency_stage_indices,
                                        request.stage_flops,
                                        request.logical_stage_bytes);
}

void FusedEquation::StampContext::stampAttentionBackwardStage(const CompiledExecutionStage& stage,
                                                              std::vector<RuntimeInputValue>& stageInputs,
                                                              std::vector<uint32_t>& dependency_stage_indices,
                                                              uint64_t stage_flops,
                                                              uint64_t logical_stage_bytes) {
    if (!stage.attention_backward) {
        throw std::runtime_error("Attention-backward stage missing compiled payload.");
    }
    const size_t expected_attention_backward_stage_inputs =
        4 + (stage.attention_backward && stage.attention_backward->use_bias ? 1 : 0) +
        (stage.attention_backward && stage.attention_backward->use_padding_mask ? 2 : 0) +
        (stage.attention_backward ? stage.attention_backward->raggedOffsetsInputCount() : 0) +
        (stage.attention_backward && stage.attention_backward->dropout_probability > 0.0f ? 2 : 0);
    if (stageInputs.size() != expected_attention_backward_stage_inputs) {
        throw std::runtime_error(
            "Attention-backward stage input count mismatch for q/k/v/dO plus optional bias, optional q/kv sequence lengths, "
            "optional ragged offsets, and optional dropout seed/offset.");
    }
    Tensor qTensor = runtimeInputTensor(stageInputs[0]);
    Tensor kTensor = runtimeInputTensor(stageInputs[1]);
    Tensor vTensor = runtimeInputTensor(stageInputs[2]);
    Tensor dOTensor = runtimeInputTensor(stageInputs[3]);
    size_t next_attention_backward_input = 4;
    std::optional<Tensor> biasTensor = std::nullopt;
    if (stage.attention_backward && stage.attention_backward->use_bias) {
        biasTensor = runtimeInputTensor(stageInputs[next_attention_backward_input++]);
    }
    std::optional<Tensor> seqLenQTensor = std::nullopt;
    std::optional<Tensor> seqLenKvTensor = std::nullopt;
    if (stage.attention_backward && stage.attention_backward->use_padding_mask) {
        seqLenQTensor = runtimeInputTensor(stageInputs[next_attention_backward_input++]);
        seqLenKvTensor = runtimeInputTensor(stageInputs[next_attention_backward_input++]);
    }
    std::optional<Tensor> qRaggedOffsetsTensor = std::nullopt;
    std::optional<Tensor> kvRaggedOffsetsTensor = std::nullopt;
    if (stage.attention_backward && stage.attention_backward->use_ragged_offsets) {
        std::tie(qRaggedOffsetsTensor, kvRaggedOffsetsTensor) =
            attentionRowPartitions(stageInputs,
                                   next_attention_backward_input,
                                   stage.attention_backward->query_row_partition_is_input,
                                   stage.attention_backward->key_value_row_partition_is_input,
                                   qTensor,
                                   kTensor,
                                   stage.attention_backward->q_layout,
                                   stage.attention_backward->k_layout);
    }
    std::optional<Tensor> dropoutSeedTensor = std::nullopt;
    std::optional<Tensor> dropoutOffsetTensor = std::nullopt;
    if (stage.attention_backward && stage.attention_backward->dropout_probability > 0.0f) {
        dropoutSeedTensor =
            runtimeInputCudnnScalarTensor(stageInputs[next_attention_backward_input++], "attention-backward dropout seed");
        dropoutOffsetTensor =
            runtimeInputCudnnScalarTensor(stageInputs[next_attention_backward_input++], "attention-backward dropout offset");
    }

    std::vector<std::optional<Tensor>> preallocated(4, std::nullopt);
    for (size_t i = 0; i < stage.outputs.size(); ++i) {
        if (stage.outputs[i].local_node_idx >= stage.expr.nodes.size()) {
            throw std::runtime_error("Attention-backward stage output node index out of range while stamping.");
        }
        const ExprOp out_op = stage.expr.nodes[stage.outputs[i].local_node_idx].op;
        size_t slot = out_op == ExprOp::ATTENTION_BACKWARD_Q      ? 0
                      : out_op == ExprOp::ATTENTION_BACKWARD_K    ? 1
                      : out_op == ExprOp::ATTENTION_BACKWARD_V    ? 2
                      : out_op == ExprOp::ATTENTION_BACKWARD_BIAS ? 3
                                                                  : 4;
        if (slot >= 4) {
            throw std::runtime_error("Attention-backward stage output op is invalid while stamping.");
        }
        preallocated[slot] = preallocatedForStageOutput(stage.outputs[i], resolveOutputDimsForStageOutput(stage, i, stageInputs));
    }

    std::shared_ptr<AttentionForwardState> savedForwardState = nullptr;
    for (const auto& [candidate_stage_idx, candidate_state] : attention_forward_state_by_stage_idx) {
        if (!candidate_state || !stageDependsOn(dependency_stage_indices, candidate_stage_idx)) {
            continue;
        }
        StampedAttention* const candidate_attention =
            stampedStages.at(candidate_stage_idx).stageAs<StampedAttention>();
        if (candidate_attention == nullptr) {
            continue;
        }
        if (candidate_attention->canProvideForwardStateFor(*stage.attention_backward,
                                                           qTensor,
                                                           kTensor,
                                                           vTensor,
                                                           biasTensor,
                                                           seqLenQTensor,
                                                           seqLenKvTensor,
                                                           qRaggedOffsetsTensor,
                                                           kvRaggedOffsetsTensor,
                                                           dropoutSeedTensor,
                                                           dropoutOffsetTensor,
                                                           dOTensor)) {
            candidate_attention->retainForwardStateForBackward();
            savedForwardState = candidate_attention->getForwardState();
            break;
        }
    }

    if (savedForwardState == nullptr && !allow_unlinked_backward_for_cross_plan_linking) {
        throw std::runtime_error(
            "Standalone Attention backward stamping is unsupported. Attention backward must be stamped "
            "with its matching forward in the same execution plan so it can consume the real forward's "
            "retained output/statistics.");
    }

    std::shared_ptr<StampedAttentionBackward> stampedAttentionBackward = equation.stampAttentionBackward(stage.attention_backward,
                                                                                                qTensor,
                                                                                                kTensor,
                                                                                                vTensor,
                                                                                                biasTensor,
                                                                                                seqLenQTensor,
                                                                                                seqLenKvTensor,
                                                                                                qRaggedOffsetsTensor,
                                                                                                kvRaggedOffsetsTensor,
                                                                                                dropoutSeedTensor,
                                                                                                dropoutOffsetTensor,
                                                                                                dOTensor,
                                                                                                preallocated,
                                                                                                stream,
                                                                                                savedForwardState);
    const std::vector<Tensor>& outputTensors = stampedAttentionBackward->getOutputTensors();
    const size_t expected_attention_backward_outputs = stage.attention_backward->use_bias ? 4 : 3;
    if (outputTensors.size() != expected_attention_backward_outputs) {
        throw std::runtime_error("Stamped attention-backward exposed an unexpected number of output tensors.");
    }
    for (size_t i = 0; i < stage.outputs.size(); ++i) {
        const ExprOp out_op = stage.expr.nodes[stage.outputs[i].local_node_idx].op;
        size_t slot = out_op == ExprOp::ATTENTION_BACKWARD_Q      ? 0
                      : out_op == ExprOp::ATTENTION_BACKWARD_K    ? 1
                      : out_op == ExprOp::ATTENTION_BACKWARD_V    ? 2
                      : out_op == ExprOp::ATTENTION_BACKWARD_BIAS ? 3
                                                                  : 4;
        if (slot >= outputTensors.size()) {
            throw std::runtime_error("Attention-backward stage output op is invalid while wiring outputs.");
        }
        const std::vector<uint64_t> output_dims = resolveOutputDimsForStageOutput(stage, i, stageInputs);
        if (outputTensors.at(slot).getDimensions() != output_dims) {
            throw std::runtime_error("Stamped attention-backward output tensor dimensions are incompatible with staged shape.");
        }
        values[stage.outputs[i].value_id] = outputTensors.at(slot);
        producer_stage_by_value_id[stage.outputs[i].value_id] = static_cast<uint32_t>(stampedStages.size());
    }
    stampedStages.emplace_back(stampedAttentionBackward, std::move(dependency_stage_indices), stage_flops, logical_stage_bytes);
}

void CompiledAttentionBackward::stampStage(StageStampRequest& request) const {
    request.context.stampAttentionBackwardStage(request.stage,
                                                request.stage_inputs,
                                                request.dependency_stage_indices,
                                                request.stage_flops,
                                                request.logical_stage_bytes);
}

static bool isCudnnAttentionTensorDType(DataType dtype) {
    return dtype == DataType::FP16 || dtype == DataType::BF16 || dtype == DataType::FP8_E4M3 || dtype == DataType::FP8_E5M2;
}

static bool isFp8AttentionTensorDType(DataType dtype) { return dtype == DataType::FP8_E4M3 || dtype == DataType::FP8_E5M2; }

static bool isFp16OrBf16AttentionTensorDType(DataType dtype) { return dtype == DataType::FP16 || dtype == DataType::BF16; }

// The shared config of an attention node (ATTENTION or a backward route), for the forward and backward stages alike.
static CompiledAttentionConfig compiledAttentionConfigFor(const ExprNode& node) {
    CompiledAttentionConfig config;
    config.q_layout = node.attention->q_layout;
    config.k_layout = node.attention->k_layout;
    config.v_layout = node.attention->v_layout;
    config.o_layout = node.attention->o_layout;
    config.mask_kind = node.attention->mask_kind;
    config.diagonal_left_bound = node.attention->diagonal_left_bound;
    config.diagonal_right_bound = node.attention->diagonal_right_bound;
    config.attention_scale = node.attention->has_scale ? std::optional<float>(node.attention->scale) : std::nullopt;
    config.use_alibi_mask = node.attention->use_alibi_mask;
    config.use_bias = node.attention->use_bias;
    config.use_padding_mask = node.attention->use_padding_mask;
    config.use_ragged_offsets = node.attention->use_ragged_offsets;
    config.query_row_partition_is_input = node.attention_ragged_offset_q_node != UINT32_MAX;
    config.key_value_row_partition_is_input = node.attention_ragged_offset_kv_node != UINT32_MAX;
    config.ragged_query_max_sequence_length = node.attention->ragged_query_max_sequence_length;
    config.ragged_kv_max_sequence_length = node.attention->ragged_kv_max_sequence_length;
    config.use_paged_kv_cache = node.attention->use_paged_kv_cache;
    config.paged_kv_max_sequence_length = node.attention->paged_kv_max_sequence_length;
    config.dropout_probability = node.attention->dropout_probability;
    config.compute_dtype = node.compute_dtype.value();
    return config;
}

shared_ptr<CompiledAttention> EquationCompiler::compileAttention(const PhysicalExpression& expr) {
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("Attention stage output_node is out of range.");
    }

    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isAttentionForwardOp(node.op)) {
        throw std::runtime_error("Attention stage output node is not ATTENTION.");
    }
    const uint32_t expected_attention_inputs =
        3u + (node.attention->use_bias ? 1u : 0u) + (node.attention->use_padding_mask ? 2u : 0u) +
        (node.attention_ragged_offset_q_node != UINT32_MAX ? 1u : 0u) +
        (node.attention_ragged_offset_kv_node != UINT32_MAX ? 1u : 0u) + (node.attention->use_paged_kv_cache ? 2u : 0u) +
        (node.attention->dropout_probability > 0.0f ? 2u : 0u) + (node.attention->use_fp8_forward_scaling ? 8u : 0u);
    if (expr.numInputs() != expected_attention_inputs) {
        throw std::runtime_error(
            "Attention stage input count mismatch for q/k/v plus optional bias, optional q/kv sequence lengths, optional ragged offsets, "
            "optional paged-KV page tables, optional dropout seed/offset, and optional FP8 scale/descale/amax tensors.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.aux == UINT32_MAX) {
        throw std::runtime_error("Attention node is missing q/k/v inputs.");
    }

    auto validate_local_input = [&](uint32_t local_idx, const char* label) -> const ExprNode& {
        if (local_idx >= expr.nodes.size()) {
            throw std::runtime_error(std::string("Attention stage ") + label + " input index is out of range.");
        }
        const ExprNode& input_node = expr.nodes[local_idx];
        if (input_node.op != ExprOp::INPUT) {
            throw std::runtime_error(std::string("Attention stage ") + label + " input must be a local INPUT node.");
        }
        if (!input_node.input_tensor_dtype.has_value()) {
            throw std::runtime_error(std::string("Attention stage ") + label + " input missing resolved input_tensor_dtype.");
        }
        return input_node;
    };

    auto validate_local_dropout_scalar = [&](uint32_t local_idx, const char* label) -> DataType {
        if (local_idx >= expr.nodes.size()) {
            throw std::runtime_error(std::string("Attention stage ") + label + " input index is out of range.");
        }
        const ExprNode& input_node = expr.nodes[local_idx];
        if (input_node.op != ExprOp::INPUT && input_node.op != ExprOp::TENSOR_RUNTIME_SCALAR) {
            throw std::runtime_error(std::string("Attention stage ") + label +
                                     " input must be a local INPUT or TENSOR_RUNTIME_SCALAR node.");
        }
        std::optional<DataType> dtype = input_node.op == ExprOp::INPUT ? input_node.input_tensor_dtype : input_node.output_dtype;
        if (!dtype.has_value()) {
            throw std::runtime_error(std::string("Attention stage ") + label + " input missing resolved dtype.");
        }
        return dtype.value();
    };

    const ExprNode& q_input = validate_local_input(node.lhs, "q");
    const ExprNode& k_input = validate_local_input(node.rhs, "k");
    const ExprNode& v_input = validate_local_input(node.aux, "v");
    const bool has_fp8_tensor =
        q_input.input_tensor_dtype.value() == DataType::FP8_E4M3 || q_input.input_tensor_dtype.value() == DataType::FP8_E5M2 ||
        k_input.input_tensor_dtype.value() == DataType::FP8_E4M3 || k_input.input_tensor_dtype.value() == DataType::FP8_E5M2 ||
        v_input.input_tensor_dtype.value() == DataType::FP8_E4M3 || v_input.input_tensor_dtype.value() == DataType::FP8_E5M2 ||
        (node.output_dtype.has_value() &&
         (node.output_dtype.value() == DataType::FP8_E4M3 || node.output_dtype.value() == DataType::FP8_E5M2));
    if (has_fp8_tensor && !node.attention->use_fp8_forward_scaling) {
        throw std::runtime_error(
            "FP8 attention tensors require explicit FP8 forward scale/descale/amax inputs; use scaledDotProductAttentionFp8Forward().");
    }
    if (node.attention->use_bias) {
        if (node.alpha_node == UINT32_MAX) {
            throw std::runtime_error("Attention node marked as using bias but is missing the bias input.");
        }
        (void)validate_local_input(node.alpha_node, "bias");
    }
    if (node.attention->use_padding_mask) {
        if (node.attention_seq_len_q_node == UINT32_MAX || node.attention_seq_len_kv_node == UINT32_MAX) {
            throw std::runtime_error("Attention node marked as using padding mask but is missing q/kv sequence length inputs.");
        }
        const ExprNode& q_len = validate_local_input(node.attention_seq_len_q_node, "q_seq_len");
        const ExprNode& kv_len = validate_local_input(node.attention_seq_len_kv_node, "kv_seq_len");
        if (q_len.input_tensor_dtype.value() != DataType::INT32 || kv_len.input_tensor_dtype.value() != DataType::INT32) {
            throw std::runtime_error("Attention padding-mask sequence length inputs must be INT32 tensors.");
        }
    }
    if (node.attention->use_ragged_offsets) {
        // A side without a row partition input is dense; the stage builds its partition when stamped.
        if (node.attention_ragged_offset_q_node == UINT32_MAX && node.attention_ragged_offset_kv_node == UINT32_MAX) {
            throw std::runtime_error("Attention node marked as using ragged offsets has no q or kv row partition input.");
        }
        for (const auto& [offsets_node, name] : {std::pair{node.attention_ragged_offset_q_node, "q_ragged_offsets"},
                                                std::pair{node.attention_ragged_offset_kv_node, "kv_ragged_offsets"}}) {
            if (offsets_node == UINT32_MAX) {
                continue;
            }
            const ExprNode& offsets = validate_local_input(offsets_node, name);
            if (!isCanonicalRowPartitionOffsetDataType(offsets.input_tensor_dtype.value())) {
                throw std::runtime_error("Attention ragged row-partition inputs must be UINT32 or UINT64 tensors.");
            }
        }
    }
    if (node.attention->use_paged_kv_cache) {
        if (node.attention_page_table_k_node == UINT32_MAX || node.attention_page_table_v_node == UINT32_MAX) {
            throw std::runtime_error("Attention node marked as using paged KV cache but is missing page-table inputs.");
        }
        const ExprNode& page_k = validate_local_input(node.attention_page_table_k_node, "page_table_k");
        const ExprNode& page_v = validate_local_input(node.attention_page_table_v_node, "page_table_v");
        if (page_k.input_tensor_dtype.value() != DataType::INT32 || page_v.input_tensor_dtype.value() != DataType::INT32) {
            throw std::runtime_error("Attention paged KV page-table inputs must be INT32 tensors.");
        }
    }
    if (node.attention->dropout_probability > 0.0f) {
        if (node.attention_dropout_seed_node == UINT32_MAX || node.attention_dropout_offset_node == UINT32_MAX) {
            throw std::runtime_error("Attention node marked as using dropout but is missing seed/offset inputs.");
        }
        const DataType seed_dtype = validate_local_dropout_scalar(node.attention_dropout_seed_node, "dropout_seed");
        const DataType offset_dtype = validate_local_dropout_scalar(node.attention_dropout_offset_node, "dropout_offset");
        if (seed_dtype != DataType::INT64 || offset_dtype != DataType::INT64) {
            throw std::runtime_error("Attention dropout seed/offset inputs must be INT64 tensors.");
        }
    }
    if (node.attention->use_fp8_forward_scaling) {
        auto validate_fp8_scalar = [&](uint32_t local_idx, const char* label) {
            if (local_idx == UINT32_MAX) {
                throw std::runtime_error(std::string("Attention FP8 forward is missing required '") + label + "' scale/descale/amax input.");
            }
            const ExprNode& input_node = validate_local_input(local_idx, label);
            if (input_node.input_tensor_dtype.value() != DataType::FP32) {
                throw std::runtime_error(std::string("Attention FP8 scalar input '") + label + "' must be an FP32 tensor.");
            }
        };
        validate_fp8_scalar(node.attention_descale_q_node, "descale_q");
        validate_fp8_scalar(node.attention_descale_k_node, "descale_k");
        validate_fp8_scalar(node.attention_descale_v_node, "descale_v");
        validate_fp8_scalar(node.attention_descale_s_node, "descale_s");
        validate_fp8_scalar(node.attention_scale_s_node, "scale_s");
        validate_fp8_scalar(node.attention_scale_o_node, "scale_o");
        validate_fp8_scalar(node.attention_amax_s_node, "amax_s");
        validate_fp8_scalar(node.attention_amax_o_node, "amax_o");
    }

    if (!node.output_dtype.has_value()) {
        throw std::runtime_error("Attention node missing resolved output_dtype.");
    }
    if (!node.compute_dtype.has_value()) {
        throw std::runtime_error("Attention node missing resolved compute_dtype.");
    }

    const DataType q_dtype = q_input.input_tensor_dtype.value();
    const DataType k_dtype = k_input.input_tensor_dtype.value();
    const DataType v_dtype = v_input.input_tensor_dtype.value();
    const DataType output_dtype = node.output_dtype.value();
    if (node.compute_dtype.value() != DataType::FP32) {
        throw std::runtime_error("cuDNN attention expression stages require FP32 compute dtype.");
    }
    if (node.attention->use_fp8_forward_scaling) {
        if (!isFp8AttentionTensorDType(q_dtype) || q_dtype != k_dtype || q_dtype != v_dtype || output_dtype != q_dtype) {
            throw std::runtime_error(
                "FP8 attention forward requires q/k/v/output to use the same FP8 dtype in Thor's experimental cuDNN path.");
        }
    } else {
        if (!isFp16OrBf16AttentionTensorDType(q_dtype) || q_dtype != k_dtype || q_dtype != v_dtype || output_dtype != q_dtype) {
            throw std::runtime_error(
                "non-FP8 attention requires q/k/v/output to use the same FP16 or BF16 dtype; insert explicit cast() nodes before attention "
                "instead of relying on hidden attention-stage conversion.");
        }
    }
    if (node.compute_dtype.value() != DataType::FP32) {
        throw std::runtime_error("cuDNN attention expression stages require FP32 compute dtype.");
    }
    if (!isCudnnAttentionTensorDType(node.output_dtype.value())) {
        throw std::runtime_error(
            "cuDNN attention expression stages require FP16, BF16, FP8_E4M3, or FP8_E5M2 output dtype. "
            "Specify AttentionOptions::output_dtype when q/k/v promotion would otherwise resolve to FP32.");
    }

    auto compiled = make_shared<CompiledAttention>();
    static_cast<CompiledAttentionConfig&>(*compiled) = compiledAttentionConfigFor(node);
    compiled->use_fp8_forward_scaling = node.attention->use_fp8_forward_scaling;
    compiled->output_dtype = node.output_dtype.value();
    return compiled;
}

shared_ptr<CompiledAttentionBackward> EquationCompiler::compileAttentionBackward(const PhysicalExpression& expr) {
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("Attention-backward stage output_node is out of range.");
    }

    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isAttentionBackwardOp(node.op)) {
        throw std::runtime_error("Attention-backward stage output node is not an attention backward op.");
    }
    const uint32_t expected_attention_backward_inputs =
        4u + (node.attention->use_bias ? 1u : 0u) + (node.attention->use_padding_mask ? 2u : 0u) +
        (node.attention_ragged_offset_q_node != UINT32_MAX ? 1u : 0u) +
        (node.attention_ragged_offset_kv_node != UINT32_MAX ? 1u : 0u) + (node.attention->use_paged_kv_cache ? 2u : 0u) +
        (node.attention->dropout_probability > 0.0f ? 2u : 0u);
    if (expr.numInputs() != expected_attention_backward_inputs) {
        throw std::runtime_error(
            "Attention-backward stage input count mismatch for q/k/v/dO plus optional bias, optional q/kv sequence lengths, optional "
            "ragged offsets, optional paged-KV page tables, and optional dropout seed/offset.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.aux == UINT32_MAX || node.alpha_node == UINT32_MAX) {
        throw std::runtime_error("Attention-backward node is missing q/k/v/dO input(s).");
    }
    if (node.op == ExprOp::ATTENTION_BACKWARD_BIAS && !node.attention->use_bias) {
        throw std::runtime_error("Attention-backward dBias output requested for an unbiased attention node.");
    }
    if (node.attention->use_ragged_offsets && node.attention->use_bias && !experimentalCudnnRaggedBiasBackwardProbeEnabled()) {
        throw std::runtime_error(
            "cuDNN primary SDPA backward does not support ragged offsets with additive bias; ragged additive bias is forward-only "
            "until a supported dBias/backward path is implemented. Set THOR_EXPERIMENTAL_CUDNN_RAGGED_BIAS_BACKWARD=1 "
            "to bypass this guard for cuDNN support-surface probing only.");
    }

    auto validate_local_input = [&](uint32_t local_idx, const char* label) -> const ExprNode& {
        if (local_idx >= expr.nodes.size()) {
            throw std::runtime_error(std::string("Attention-backward stage ") + label + " input index is out of range.");
        }
        const ExprNode& input_node = expr.nodes[local_idx];
        if (input_node.op != ExprOp::INPUT) {
            throw std::runtime_error(std::string("Attention-backward stage ") + label + " input must be a local INPUT node.");
        }
        if (!input_node.input_tensor_dtype.has_value()) {
            throw std::runtime_error(std::string("Attention-backward stage ") + label + " input missing resolved input_tensor_dtype.");
        }
        return input_node;
    };

    auto validate_local_dropout_scalar = [&](uint32_t local_idx, const char* label) -> DataType {
        if (local_idx >= expr.nodes.size()) {
            throw std::runtime_error(std::string("Attention-backward stage ") + label + " input index is out of range.");
        }
        const ExprNode& input_node = expr.nodes[local_idx];
        if (input_node.op != ExprOp::INPUT && input_node.op != ExprOp::TENSOR_RUNTIME_SCALAR) {
            throw std::runtime_error(std::string("Attention-backward stage ") + label +
                                     " input must be a local INPUT or TENSOR_RUNTIME_SCALAR node.");
        }
        std::optional<DataType> dtype = input_node.op == ExprOp::INPUT ? input_node.input_tensor_dtype : input_node.output_dtype;
        if (!dtype.has_value()) {
            throw std::runtime_error(std::string("Attention-backward stage ") + label + " input missing resolved dtype.");
        }
        return dtype.value();
    };

    const ExprNode& q = validate_local_input(node.lhs, "q");
    const ExprNode& k = validate_local_input(node.rhs, "k");
    const ExprNode& v = validate_local_input(node.aux, "v");
    const ExprNode& dO = validate_local_input(node.alpha_node, "dO");
    if (node.attention->use_bias) {
        if (node.beta_node == UINT32_MAX) {
            throw std::runtime_error("Attention-backward node marked as using bias but is missing the bias input.");
        }
        (void)validate_local_input(node.beta_node, "bias");
    }
    if (node.attention->use_padding_mask) {
        if (node.attention_seq_len_q_node == UINT32_MAX || node.attention_seq_len_kv_node == UINT32_MAX) {
            throw std::runtime_error("Attention-backward node marked as using padding mask but is missing q/kv sequence length inputs.");
        }
        const ExprNode& q_len = validate_local_input(node.attention_seq_len_q_node, "q_seq_len");
        const ExprNode& kv_len = validate_local_input(node.attention_seq_len_kv_node, "kv_seq_len");
        if (q_len.input_tensor_dtype.value() != DataType::INT32 || kv_len.input_tensor_dtype.value() != DataType::INT32) {
            throw std::runtime_error("Attention-backward padding-mask sequence length inputs must be INT32 tensors.");
        }
    }
    if (node.attention->use_ragged_offsets) {
        // A side without a row partition input is dense; the stage builds its partition when stamped.
        if (node.attention_ragged_offset_q_node == UINT32_MAX && node.attention_ragged_offset_kv_node == UINT32_MAX) {
            throw std::runtime_error("Attention-backward node marked as using ragged offsets has no q or kv row partition input.");
        }
        for (const auto& [offsets_node, name] : {std::pair{node.attention_ragged_offset_q_node, "q_ragged_offsets"},
                                                std::pair{node.attention_ragged_offset_kv_node, "kv_ragged_offsets"}}) {
            if (offsets_node == UINT32_MAX) {
                continue;
            }
            const ExprNode& offsets = validate_local_input(offsets_node, name);
            if (!isCanonicalRowPartitionOffsetDataType(offsets.input_tensor_dtype.value())) {
                throw std::runtime_error("Attention-backward ragged row-partition inputs must be UINT32 or UINT64 tensors.");
            }
        }
    }
    if (node.attention->use_paged_kv_cache && !experimentalCudnnAttentionSupportSurfaceProbeEnabled()) {
        throw std::runtime_error(
            "Attention-backward with paged KV cache is not enabled; the paged KV path is inference-only until training semantics are "
            "defined.");
    }
    if (node.attention->dropout_probability > 0.0f) {
        if (node.attention_dropout_seed_node == UINT32_MAX || node.attention_dropout_offset_node == UINT32_MAX) {
            throw std::runtime_error("Attention-backward node marked as using dropout but is missing seed/offset inputs.");
        }
        const DataType seed_dtype = validate_local_dropout_scalar(node.attention_dropout_seed_node, "dropout_seed");
        const DataType offset_dtype = validate_local_dropout_scalar(node.attention_dropout_offset_node, "dropout_offset");
        if (seed_dtype != DataType::INT64 || offset_dtype != DataType::INT64) {
            throw std::runtime_error("Attention-backward dropout seed/offset inputs must be INT64 tensors.");
        }
    }

    if (!node.compute_dtype.has_value()) {
        throw std::runtime_error("Attention-backward node missing resolved compute_dtype.");
    }
    if (node.compute_dtype.value() != DataType::FP32) {
        throw std::runtime_error("cuDNN attention-backward expression stages require FP32 compute dtype.");
    }
    const DataType q_dtype = q.input_tensor_dtype.value();
    const DataType k_dtype = k.input_tensor_dtype.value();
    const DataType v_dtype = v.input_tensor_dtype.value();
    const DataType dO_dtype = dO.input_tensor_dtype.value();
    if (!isFp16OrBf16AttentionTensorDType(q_dtype) || q_dtype != k_dtype || q_dtype != v_dtype || q_dtype != dO_dtype) {
        throw std::runtime_error(
            "attention backward requires q/k/v/dO to use the same FP16 or BF16 dtype; insert explicit cast() nodes outside "
            "attention instead of relying on hidden attention-stage conversion.");
    }

    auto compiled = make_shared<CompiledAttentionBackward>();
    static_cast<CompiledAttentionConfig&>(*compiled) = compiledAttentionConfigFor(node);
    compiled->dQ_dtype = q_dtype;
    compiled->dK_dtype = k_dtype;
    compiled->dV_dtype = v_dtype;
    for (const ExprNode& route_node : expr.nodes) {
        switch (route_node.op) {
            case ExprOp::ATTENTION_BACKWARD_Q:
                compiled->logical_produces_dq = true;
                break;
            case ExprOp::ATTENTION_BACKWARD_K:
                compiled->logical_produces_dk = true;
                break;
            case ExprOp::ATTENTION_BACKWARD_V:
                compiled->logical_produces_dv = true;
                break;
            case ExprOp::ATTENTION_BACKWARD_BIAS:
                compiled->logical_produces_dbias = true;
                break;
            default:
                break;
        }
    }
    if (!compiled->logical_produces_dq && !compiled->logical_produces_dk && !compiled->logical_produces_dv &&
        !compiled->logical_produces_dbias) {
        throw std::runtime_error("Attention-backward stage has no authored logical gradient output routes.");
    }
    return compiled;
}

// FusedEquation::stampAttention and stampAttentionBackward.

static CudnnRaggedAttentionScratch makeRaggedAttentionScratch(const TensorPlacement& placement, uint64_t batchSize) {
    if (batchSize == 0) {
        throw std::runtime_error("Ragged attention scratch requires a non-zero batch size.");
    }
    return CudnnRaggedAttentionScratch{
        .seqLenQ = Tensor(placement, TensorDescriptor(DataType::INT32, {batchSize})),
        .seqLenKv = Tensor(placement, TensorDescriptor(DataType::INT32, {batchSize})),
        .qElementOffsets = Tensor(placement, TensorDescriptor(DataType::INT32, {batchSize + 1})),
        .kElementOffsets = Tensor(placement, TensorDescriptor(DataType::INT32, {batchSize + 1})),
        .vElementOffsets = Tensor(placement, TensorDescriptor(DataType::INT32, {batchSize + 1})),
        .oElementOffsets = Tensor(placement, TensorDescriptor(DataType::INT32, {batchSize + 1})),
    };
}

std::shared_ptr<StampedAttention> FusedEquation::stampAttention(const std::shared_ptr<CompiledAttention>& compiledStage,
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
                                                                const std::optional<Tensor>& descale_q,
                                                                const std::optional<Tensor>& descale_k,
                                                                const std::optional<Tensor>& descale_v,
                                                                const std::optional<Tensor>& descale_s,
                                                                const std::optional<Tensor>& scale_s,
                                                                const std::optional<Tensor>& scale_o,
                                                                const std::optional<Tensor>& amax_s,
                                                                const std::optional<Tensor>& amax_o,
                                                                std::optional<Tensor> preallocatedOutput,
                                                                const Stream& stream,
                                                                std::shared_ptr<AttentionForwardState> forward_state) const {
    if (!compiledStage) {
        throw std::runtime_error("stampAttention requires non-null compiled stage.");
    }

    if (q.getDataType() != compiledStage->output_dtype || k.getDataType() != compiledStage->output_dtype ||
        v.getDataType() != compiledStage->output_dtype) {
        throw std::runtime_error(
            "Attention q/k/v tensor dtypes must match the compiled attention output dtype exactly. "
            "Thor will not implicitly convert attention operands during stamping.");
    }
    std::optional<Tensor> boundBias = std::nullopt;
    if (compiledStage->use_bias) {
        if (!bias.has_value()) {
            throw std::runtime_error("stampAttention requires an additive bias tensor for this compiled stage.");
        }
        boundBias = bias.value();
    }

    std::vector<std::vector<uint64_t>> stage_input_dims{q.getDimensions(), k.getDimensions(), v.getDimensions()};
    if (compiledStage->use_bias && boundBias.has_value()) {
        stage_input_dims.push_back(boundBias->getDimensions());
    }
    if (compiledStage->use_padding_mask) {
        if (!seq_len_q.has_value() || !seq_len_kv.has_value()) {
            throw std::runtime_error("stampAttention requires q/kv sequence length tensors for padding-mask attention.");
        }
        stage_input_dims.push_back(seq_len_q->getDimensions());
        stage_input_dims.push_back(seq_len_kv->getDimensions());
    }
    if (compiledStage->use_ragged_offsets) {
        if (!q_ragged_offsets.has_value() || !kv_ragged_offsets.has_value()) {
            throw std::runtime_error("stampAttention requires q/kv ragged offset tensors for ragged attention.");
        }
        stage_input_dims.push_back(q_ragged_offsets->getDimensions());
        stage_input_dims.push_back(kv_ragged_offsets->getDimensions());
    }
    if (compiledStage->use_paged_kv_cache) {
        if (!page_table_k.has_value() || !page_table_v.has_value()) {
            throw std::runtime_error("stampAttention requires K/V page-table tensors for paged KV attention.");
        }
        stage_input_dims.push_back(page_table_k->getDimensions());
        stage_input_dims.push_back(page_table_v->getDimensions());
    }
    if (compiledStage->dropout_probability > 0.0f) {
        if (!dropout_seed.has_value() || !dropout_offset.has_value()) {
            throw std::runtime_error("stampAttention requires dropout seed/offset tensors for attention dropout.");
        }
        stage_input_dims.push_back(dropout_seed->getDimensions());
        stage_input_dims.push_back(dropout_offset->getDimensions());
    }
    if (compiledStage->use_fp8_forward_scaling) {
        if (!descale_q.has_value() || !descale_k.has_value() || !descale_v.has_value() || !descale_s.has_value() || !scale_s.has_value() ||
            !scale_o.has_value() || !amax_s.has_value() || !amax_o.has_value()) {
            throw std::runtime_error("stampAttention requires FP8 descale/scale/amax tensors for this compiled stage.");
        }
        stage_input_dims.push_back(descale_q->getDimensions());
        stage_input_dims.push_back(descale_k->getDimensions());
        stage_input_dims.push_back(descale_v->getDimensions());
        stage_input_dims.push_back(descale_s->getDimensions());
        stage_input_dims.push_back(scale_s->getDimensions());
        stage_input_dims.push_back(scale_o->getDimensions());
        stage_input_dims.push_back(amax_s->getDimensions());
        stage_input_dims.push_back(amax_o->getDimensions());
    }
    const std::vector<uint64_t> output_dims = resolveAttentionOutputDimsFromInputs(*compiledStage, stage_input_dims);
    uint64_t raggedBatchSize = 0;
    if (compiledStage->use_ragged_offsets) {
        if (!q_ragged_offsets.has_value() || !kv_ragged_offsets.has_value()) {
            throw std::runtime_error("stampAttention requires q/kv ragged offset tensors for ragged attention.");
        }
        const auto& qOffsetDims = q_ragged_offsets->getDimensions();
        const auto& kvOffsetDims = kv_ragged_offsets->getDimensions();
        if (qOffsetDims.size() != 1 || qOffsetDims != kvOffsetDims || qOffsetDims.at(0) < 2) {
            throw std::runtime_error("Attention ragged q/kv row partitions must both have shape [B+1].");
        }
        raggedBatchSize = qOffsetDims.at(0) - 1;
    }
    const bool queryPackedRagged = compiledStage->use_ragged_offsets && q.getDimensions().size() == 3;
    const bool kvPackedRagged = compiledStage->use_ragged_offsets && k.getDimensions().size() == 3;
    const AttentionTensorLogicalDims qLogical = queryPackedRagged
                                                     ? packedRaggedAttentionDims(q.getDimensions(),
                                                                                 raggedBatchSize,
                                                                                 compiledStage->ragged_query_max_sequence_length,
                                                                                 compiledStage->q_layout,
                                                                                 "q")
                                                     : logicalAttentionDims(q.getDimensions(), compiledStage->q_layout, "q");
    const AttentionTensorLogicalDims kLogical = kvPackedRagged
                                                     ? packedRaggedAttentionDims(k.getDimensions(),
                                                                                 raggedBatchSize,
                                                                                 compiledStage->ragged_kv_max_sequence_length,
                                                                                 compiledStage->k_layout,
                                                                                 "k")
                                                     : logicalAttentionDims(k.getDimensions(), compiledStage->k_layout, "k");
    const AttentionTensorLogicalDims vLogical = kvPackedRagged
                                                     ? packedRaggedAttentionDims(v.getDimensions(),
                                                                                 raggedBatchSize,
                                                                                 compiledStage->ragged_kv_max_sequence_length,
                                                                                 compiledStage->v_layout,
                                                                                 "v")
                                                     : logicalAttentionDims(v.getDimensions(), compiledStage->v_layout, "v");
    std::optional<CudnnRaggedAttentionScratch> raggedScratch = std::nullopt;
    if (compiledStage->use_ragged_offsets) {
        raggedScratch = makeRaggedAttentionScratch(q.getPlacement(), raggedBatchSize);
    }

    Tensor output;
    if (preallocatedOutput.has_value()) {
        output = preallocatedOutput.value();
        if (output.getPlacement() != q.getPlacement()) {
            throw std::runtime_error("Preallocated attention output tensor placement does not match the input placement.");
        }
        if (output.getDescriptor().getDataType() != compiledStage->output_dtype) {
            throw std::runtime_error("Preallocated attention output tensor dtype does not match the compiled output dtype.");
        }
        if (output.getDimensions() != output_dims) {
            throw std::runtime_error("Preallocated attention output tensor dimensions are incompatible with the attention output shape.");
        }
    } else {
        TensorDescriptor outputDescriptor(compiledStage->output_dtype, output_dims);
        output = Tensor(q.getPlacement(), outputDescriptor);
    }

    if (compiledStage->use_padding_mask) {
        auto validate_seq_len = [&](const std::optional<Tensor>& tensor, const char* label) {
            if (!tensor.has_value()) {
                throw std::runtime_error(std::string("Attention padding-mask missing ") + label + " tensor.");
            }
            if (tensor->getPlacement() != q.getPlacement()) {
                throw std::runtime_error(std::string("Attention padding-mask ") + label + " placement must match q.");
            }
            if (tensor->getDataType() != DataType::INT32) {
                throw std::runtime_error(std::string("Attention padding-mask ") + label + " dtype must be INT32.");
            }
            if (tensor->getDimensions() != std::vector<uint64_t>{qLogical.batch}) {
                throw std::runtime_error(std::string("Attention padding-mask ") + label + " shape must be [B].");
            }
        };
        validate_seq_len(seq_len_q, "q_seq_len");
        validate_seq_len(seq_len_kv, "kv_seq_len");
    }
    if (compiledStage->use_ragged_offsets) {
        auto validate_ragged_offset = [&](const std::optional<Tensor>& tensor, const char* label) {
            if (!tensor.has_value()) {
                throw std::runtime_error(std::string("Attention ragged missing ") + label + " tensor.");
            }
            if (tensor->getPlacement() != q.getPlacement()) {
                throw std::runtime_error(std::string("Attention ragged ") + label + " placement must match q.");
            }
            if (!isCanonicalRowPartitionOffsetDataType(tensor->getDataType())) {
                throw std::runtime_error(std::string("Attention ragged ") + label +
                                         " must use canonical UINT32 or UINT64 row-partition offsets.");
            }
            if (tensor->getDimensions() != std::vector<uint64_t>{qLogical.batch + 1}) {
                throw std::runtime_error(std::string("Attention ragged ") + label + " shape must be [B + 1].");
            }
        };
        validate_ragged_offset(q_ragged_offsets, "q_offsets");
        validate_ragged_offset(kv_ragged_offsets, "kv_offsets");
    }
    if (compiledStage->use_paged_kv_cache) {
        auto validate_page_table = [&](const std::optional<Tensor>& tensor, const char* label) {
            if (!tensor.has_value()) {
                throw std::runtime_error(std::string("Attention paged KV missing ") + label + " tensor.");
            }
            if (tensor->getPlacement() != q.getPlacement()) {
                throw std::runtime_error(std::string("Attention paged KV ") + label + " placement must match q.");
            }
            if (tensor->getDataType() != DataType::INT32) {
                throw std::runtime_error(std::string("Attention paged KV ") + label + " dtype must be INT32.");
            }
            if (compiledStage->paged_kv_max_sequence_length <= 0) {
                throw std::runtime_error("Attention paged KV max sequence length must be positive.");
            }
            const uint64_t max_kv = static_cast<uint64_t>(compiledStage->paged_kv_max_sequence_length);
            const uint64_t block_size = std::string(label).find("page_table_v") != std::string::npos ? vLogical.sequence_length
                                                                                                     : kLogical.sequence_length;
            const std::vector<uint64_t> expected{qLogical.batch, 1, ceilDivPositive(max_kv, block_size), 1};
            if (tensor->getDimensions() != expected) {
                throw std::runtime_error(std::string("Attention paged KV ") + label + " shape must be [B,1,ceil(Skv/block),1].");
            }
        };
        validate_page_table(page_table_k, "page_table_k");
        validate_page_table(page_table_v, "page_table_v");
    }
    if (compiledStage->dropout_probability > 0.0f) {
        auto validate_dropout_scalar = [&](const std::optional<Tensor>& tensor, const char* label) {
            if (!tensor.has_value()) {
                throw std::runtime_error(std::string("Attention dropout missing ") + label + " tensor.");
            }
            if (tensor->getPlacement() != q.getPlacement()) {
                throw std::runtime_error(std::string("Attention dropout ") + label + " placement must match q.");
            }
            if (tensor->getDataType() != DataType::INT64) {
                throw std::runtime_error(std::string("Attention dropout ") + label + " dtype must be INT64.");
            }
            if (tensor->getDimensions() != std::vector<uint64_t>{1, 1, 1, 1}) {
                throw std::runtime_error(std::string("Attention dropout ") + label + " shape must be [1,1,1,1].");
            }
        };
        validate_dropout_scalar(dropout_seed, "seed");
        validate_dropout_scalar(dropout_offset, "offset");
    }
    if (compiledStage->use_fp8_forward_scaling) {
        auto validate_fp8_scalar = [&](const std::optional<Tensor>& tensor, const char* label) {
            if (!tensor.has_value()) {
                throw std::runtime_error(std::string("Attention FP8 missing ") + label + " tensor.");
            }
            if (tensor->getPlacement() != q.getPlacement()) {
                throw std::runtime_error(std::string("Attention FP8 ") + label + " placement must match q.");
            }
            if (tensor->getDataType() != DataType::FP32) {
                throw std::runtime_error(std::string("Attention FP8 ") + label + " dtype must be FP32.");
            }
            if (tensor->getDimensions() != std::vector<uint64_t>{1, 1, 1, 1}) {
                throw std::runtime_error(std::string("Attention FP8 ") + label + " shape must be [1,1,1,1].");
            }
        };
        validate_fp8_scalar(descale_q, "descale_q");
        validate_fp8_scalar(descale_k, "descale_k");
        validate_fp8_scalar(descale_v, "descale_v");
        validate_fp8_scalar(descale_s, "descale_s");
        validate_fp8_scalar(scale_s, "scale_s");
        validate_fp8_scalar(scale_o, "scale_o");
        validate_fp8_scalar(amax_s, "amax_s");
        validate_fp8_scalar(amax_o, "amax_o");
    }

    // Build and validate the cuDNN descriptor during stamping so shape/layout errors fail before execution.
    (void)compiledStage->descriptorFor(q, k, v, output, raggedBatchSize);
    if (compiledStage->use_bias && boundBias.has_value()) {
        if (!isAllowedAttentionBiasDims(boundBias->getDimensions(), qLogical.batch, qLogical.heads, qLogical.sequence_length, kLogical.sequence_length)) {
            throw std::runtime_error("Attention additive bias must have shape " +
                                     attentionBiasShapeDescription(qLogical.batch, qLogical.heads, qLogical.sequence_length, kLogical.sequence_length) + ".");
        }
        if (boundBias->getDataType() != compiledStage->compute_dtype) {
            throw std::runtime_error(
                "Attention additive bias dtype must match attention compute dtype; Thor does not insert hidden bias dtype conversions for "
                "cuDNN attention.");
        }
    }

    if (forward_state) {
        forward_state->output = output;
        forward_state->has_valid_stats = false;
    }

    return make_shared<StampedAttention>(compiledStage,
                                         q,
                                         k,
                                         v,
                                         boundBias,
                                         seq_len_q,
                                         seq_len_kv,
                                         q_ragged_offsets,
                                         kv_ragged_offsets,
                                         raggedScratch,
                                         page_table_k,
                                         page_table_v,
                                         dropout_seed,
                                         dropout_offset,
                                         descale_q,
                                         descale_k,
                                         descale_v,
                                         descale_s,
                                         scale_s,
                                         scale_o,
                                         amax_s,
                                         amax_o,
                                         output,
                                         stream,
                                         std::move(forward_state));
}

std::shared_ptr<StampedAttentionBackward> FusedEquation::stampAttentionBackward(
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
    std::shared_ptr<AttentionForwardState> saved_forward_state) const {
    if (!compiledStage) {
        throw std::runtime_error("stampAttentionBackward requires non-null compiled stage.");
    }

    if (q.getDataType() != compiledStage->dQ_dtype || k.getDataType() != compiledStage->dK_dtype ||
        v.getDataType() != compiledStage->dV_dtype) {
        throw std::runtime_error(
            "Attention-backward q/k/v tensor dtypes must match the compiled gradient dtypes exactly. "
            "Thor will not implicitly convert attention operands during stamping.");
    }
    if (dO.getDataType() != q.getDataType()) {
        throw std::runtime_error(
            "Attention-backward dO dtype must match q/k/v for the current cuDNN path. "
            "Thor will not implicitly convert attention gradients during stamping.");
    }
    std::optional<Tensor> boundBias = std::nullopt;
    if (compiledStage->use_bias) {
        if (!bias.has_value()) {
            throw std::runtime_error("stampAttentionBackward requires an additive bias tensor for this compiled stage.");
        }
        boundBias = bias.value();
    }

    std::vector<std::vector<uint64_t>> stage_input_dims{
        q.getDimensions(), k.getDimensions(), v.getDimensions(), dO.getDimensions()};
    std::vector<std::vector<uint64_t>> forward_input_dims{stage_input_dims[0], stage_input_dims[1], stage_input_dims[2]};
    if (compiledStage->use_bias) {
        forward_input_dims.push_back(boundBias->getDimensions());
        stage_input_dims.push_back(boundBias->getDimensions());
    }
    if (compiledStage->use_padding_mask) {
        if (!seq_len_q.has_value() || !seq_len_kv.has_value()) {
            throw std::runtime_error("stampAttentionBackward requires q/kv sequence length tensors for padding-mask attention.");
        }
        forward_input_dims.push_back(seq_len_q->getDimensions());
        forward_input_dims.push_back(seq_len_kv->getDimensions());
        stage_input_dims.push_back(seq_len_q->getDimensions());
        stage_input_dims.push_back(seq_len_kv->getDimensions());
    }
    if (compiledStage->use_ragged_offsets) {
        if (!q_ragged_offsets.has_value() || !kv_ragged_offsets.has_value()) {
            throw std::runtime_error("stampAttentionBackward requires q/kv ragged offset tensors for ragged attention.");
        }
        forward_input_dims.push_back(q_ragged_offsets->getDimensions());
        forward_input_dims.push_back(kv_ragged_offsets->getDimensions());
        stage_input_dims.push_back(q_ragged_offsets->getDimensions());
        stage_input_dims.push_back(kv_ragged_offsets->getDimensions());
    }
    if (compiledStage->dropout_probability > 0.0f) {
        if (!dropout_seed.has_value() || !dropout_offset.has_value()) {
            throw std::runtime_error("stampAttentionBackward requires dropout seed/offset tensors for attention dropout.");
        }
        forward_input_dims.push_back(dropout_seed->getDimensions());
        forward_input_dims.push_back(dropout_offset->getDimensions());
        stage_input_dims.push_back(dropout_seed->getDimensions());
        stage_input_dims.push_back(dropout_offset->getDimensions());
    }
    const std::vector<uint64_t> o_dims = resolveAttentionOutputDimsFromInputs(
        makeForwardAttentionView(*compiledStage, dO.getDataType(), ".stats_forward"), forward_input_dims);
    uint64_t raggedBatchSize = 0;
    if (compiledStage->use_ragged_offsets) {
        if (!q_ragged_offsets.has_value() || !kv_ragged_offsets.has_value()) {
            throw std::runtime_error("stampAttentionBackward requires q/kv ragged offset tensors for ragged attention.");
        }
        const auto& qOffsetDims = q_ragged_offsets->getDimensions();
        const auto& kvOffsetDims = kv_ragged_offsets->getDimensions();
        if (qOffsetDims.size() != 1 || qOffsetDims != kvOffsetDims || qOffsetDims.at(0) < 2) {
            throw std::runtime_error("Attention-backward ragged q/kv row partitions must both have shape [B+1].");
        }
        raggedBatchSize = qOffsetDims.at(0) - 1;
    }
    const bool queryPackedRagged = compiledStage->use_ragged_offsets && q.getDimensions().size() == 3;
    const bool kvPackedRagged = compiledStage->use_ragged_offsets && k.getDimensions().size() == 3;
    const AttentionTensorLogicalDims qLogical = queryPackedRagged
                                                     ? packedRaggedAttentionDims(q.getDimensions(),
                                                                                 raggedBatchSize,
                                                                                 compiledStage->ragged_query_max_sequence_length,
                                                                                 compiledStage->q_layout,
                                                                                 "q")
                                                     : logicalAttentionDims(q.getDimensions(), compiledStage->q_layout, "q");
    const AttentionTensorLogicalDims kLogical = kvPackedRagged
                                                     ? packedRaggedAttentionDims(k.getDimensions(),
                                                                                 raggedBatchSize,
                                                                                 compiledStage->ragged_kv_max_sequence_length,
                                                                                 compiledStage->k_layout,
                                                                                 "k")
                                                     : logicalAttentionDims(k.getDimensions(), compiledStage->k_layout, "k");
    std::optional<CudnnRaggedAttentionScratch> raggedScratch = std::nullopt;
    if (compiledStage->use_ragged_offsets) {
        raggedScratch = makeRaggedAttentionScratch(q.getPlacement(), raggedBatchSize);
    }
    if (dO.getDimensions() != o_dims) {
        throw std::runtime_error("Attention-backward dO dimensions do not match the corresponding forward attention output shape.");
    }

    auto make_or_validate_output = [&](size_t idx, DataType dtype, const std::vector<uint64_t>& dims, const char* label) {
        if (idx < preallocatedOutputs.size() && preallocatedOutputs[idx].has_value()) {
            Tensor out = preallocatedOutputs[idx].value();
            if (out.getPlacement() != q.getPlacement()) {
                throw std::runtime_error(std::string("Preallocated attention-backward ") + label +
                                         " placement does not match q placement.");
            }
            if (out.getDescriptor().getDataType() != dtype) {
                throw std::runtime_error(std::string("Preallocated attention-backward ") + label + " dtype does not match compiled dtype.");
            }
            if (out.getDimensions() != dims) {
                throw std::runtime_error(std::string("Preallocated attention-backward ") + label + " dimensions are incompatible.");
            }
            return out;
        }
        return Tensor(q.getPlacement(), TensorDescriptor(dtype, dims));
    };

    Tensor dQ = make_or_validate_output(0, compiledStage->dQ_dtype, q.getDimensions(), "dQ");
    Tensor dK = make_or_validate_output(1, compiledStage->dK_dtype, k.getDimensions(), "dK");
    Tensor dV = make_or_validate_output(2, compiledStage->dV_dtype, v.getDimensions(), "dV");
    Tensor oScratch(q.getPlacement(), TensorDescriptor(dO.getDataType(), o_dims));
    Tensor stats(q.getPlacement(),
                 TensorDescriptor(DataType::FP32, {qLogical.batch, qLogical.heads, qLogical.sequence_length, 1}));
    const std::vector<uint64_t> denseBiasDims{qLogical.batch, qLogical.heads, qLogical.sequence_length, kLogical.sequence_length};
    std::optional<Tensor> dBiasScratch = std::nullopt;
    if (compiledStage->use_bias) {
        dBiasScratch = make_or_validate_output(3, q.getDataType(), denseBiasDims, "dBias");
    }

    if (compiledStage->use_padding_mask) {
        auto validate_seq_len = [&](const std::optional<Tensor>& tensor, const char* label) {
            if (!tensor.has_value()) {
                throw std::runtime_error(std::string("Attention-backward padding-mask missing ") + label + " tensor.");
            }
            if (tensor->getPlacement() != q.getPlacement()) {
                throw std::runtime_error(std::string("Attention-backward padding-mask ") + label + " placement must match q.");
            }
            if (tensor->getDataType() != DataType::INT32) {
                throw std::runtime_error(std::string("Attention-backward padding-mask ") + label + " dtype must be INT32.");
            }
            if (tensor->getDimensions() != std::vector<uint64_t>{qLogical.batch}) {
                throw std::runtime_error(std::string("Attention-backward padding-mask ") + label + " shape must be [B].");
            }
        };
        validate_seq_len(seq_len_q, "q_seq_len");
        validate_seq_len(seq_len_kv, "kv_seq_len");
    }
    if (compiledStage->use_ragged_offsets) {
        auto validate_ragged_offset = [&](const std::optional<Tensor>& tensor, const char* label) {
            if (!tensor.has_value()) {
                throw std::runtime_error(std::string("Attention-backward ragged missing ") + label + " tensor.");
            }
            if (tensor->getPlacement() != q.getPlacement()) {
                throw std::runtime_error(std::string("Attention-backward ragged ") + label + " placement must match q.");
            }
            if (!isCanonicalRowPartitionOffsetDataType(tensor->getDataType())) {
                throw std::runtime_error(std::string("Attention-backward ragged ") + label +
                                         " must use canonical UINT32 or UINT64 row-partition offsets.");
            }
            if (tensor->getDimensions() != std::vector<uint64_t>{qLogical.batch + 1}) {
                throw std::runtime_error(std::string("Attention-backward ragged ") + label + " shape must be [B + 1].");
            }
        };
        validate_ragged_offset(q_ragged_offsets, "q_offsets");
        validate_ragged_offset(kv_ragged_offsets, "kv_offsets");
    }
    if (compiledStage->dropout_probability > 0.0f) {
        auto validate_dropout_scalar = [&](const std::optional<Tensor>& tensor, const char* label) {
            if (!tensor.has_value()) {
                throw std::runtime_error(std::string("Attention-backward dropout missing ") + label + " tensor.");
            }
            if (tensor->getPlacement() != q.getPlacement()) {
                throw std::runtime_error(std::string("Attention-backward dropout ") + label + " placement must match q.");
            }
            if (tensor->getDataType() != DataType::INT64) {
                throw std::runtime_error(std::string("Attention-backward dropout ") + label + " dtype must be INT64.");
            }
            if (tensor->getDimensions() != std::vector<uint64_t>{1, 1, 1, 1}) {
                throw std::runtime_error(std::string("Attention-backward dropout ") + label + " shape must be [1,1,1,1].");
            }
        };
        validate_dropout_scalar(dropout_seed, "seed");
        validate_dropout_scalar(dropout_offset, "offset");
    }

    (void)compiledStage->descriptorFor(q, k, v, oScratch, raggedBatchSize);
    if (compiledStage->use_bias && boundBias.has_value()) {
        if (!isAllowedAttentionBiasDims(boundBias->getDimensions(),
                                        qLogical.batch,
                                        qLogical.heads,
                                        qLogical.sequence_length,
                                        kLogical.sequence_length)) {
            throw std::runtime_error(
                "Attention-backward additive bias must have shape " +
                attentionBiasShapeDescription(qLogical.batch, qLogical.heads, qLogical.sequence_length, kLogical.sequence_length) +
                "; sequence-broadcast bias is materialized to dense by production autodiff before cuDNN backward, and dense "
                "dBias is explicitly reduced afterward.");
        }
        if (boundBias->getDataType() != compiledStage->compute_dtype) {
            throw std::runtime_error(
                "Attention-backward additive bias dtype must match attention compute dtype; Thor does not insert hidden bias dtype "
                "conversions for cuDNN attention.");
        }
    }
    return make_shared<StampedAttentionBackward>(compiledStage,
                                                 q,
                                                 k,
                                                 v,
                                                 boundBias,
                                                 seq_len_q,
                                                 seq_len_kv,
                                                 q_ragged_offsets,
                                                 kv_ragged_offsets,
                                                 raggedScratch,
                                                 dropout_seed,
                                                 dropout_offset,
                                                 dO,
                                                 dQ,
                                                 dK,
                                                 dV,
                                                 oScratch,
                                                 stats,
                                                 dBiasScratch,
                                                 stream,
                                                 std::move(saved_forward_state));
}

}  // namespace ThorImplementation

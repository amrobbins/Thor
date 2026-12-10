#include "Utilities/Expression/AttentionStage.h"

#include <limits>
#include <stdexcept>
#include <string>

#include "DeepLearning/Implementation/Tensor/RowPartitionRuntime.h"
#include "Utilities/Common/GpuMemoryDiagnostics.h"
#include "Utilities/Expression/EquationCompiler.h"
#include "Utilities/Expression/EquationCompilerInternal.h"
#include "Utilities/Expression/FusedEquationInternal.h"
#include "Utilities/Expression/StampedEquationInternal.h"
#include "Utilities/TensorOperations/DeepLearning/CudnnTensorContract.h"
#include "Utilities/TensorOperations/Ragged/RowPartitionDTypePolicy.h"

// The compile functions came from EquationCompiler.cpp, which uses namespace std.
using namespace std;

namespace ThorImplementation {

namespace {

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
        (stage.attention->use_ragged_offsets ? 2 : 0) + (stage.attention->use_paged_kv_cache ? 2 : 0) +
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
        qRaggedOffsetsTensor = runtimeInputTensor(stageInputs[next_attention_input++]);
        kvRaggedOffsetsTensor = runtimeInputTensor(stageInputs[next_attention_input++]);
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
    auto preallocated_it = preallocated_final_outputs_by_name.find(stageOutput.name);
    std::optional<Tensor> preallocated = std::nullopt;
    if (preallocated_it != preallocated_final_outputs_by_name.end()) {
        preallocated = preallocated_it->second;
    }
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
        (stage.attention_backward && stage.attention_backward->use_ragged_offsets ? 2 : 0) +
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
        qRaggedOffsetsTensor = runtimeInputTensor(stageInputs[next_attention_backward_input++]);
        kvRaggedOffsetsTensor = runtimeInputTensor(stageInputs[next_attention_backward_input++]);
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
        auto preallocated_it = preallocated_final_outputs_by_name.find(stage.outputs[i].name);
        if (preallocated_it != preallocated_final_outputs_by_name.end()) {
            preallocated[slot] = preallocated_it->second;
        }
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

shared_ptr<CompiledAttention> EquationCompiler::compileAttention(const PhysicalExpression& expr) {
    if (expr.output_node >= expr.nodes.size()) {
        throw std::runtime_error("Attention stage output_node is out of range.");
    }

    const ExprNode& node = expr.nodes[expr.output_node];
    if (!isAttentionForwardOp(node.op)) {
        throw std::runtime_error("Attention stage output node is not ATTENTION.");
    }
    const uint32_t expected_attention_inputs =
        3u + (node.attention_use_bias ? 1u : 0u) + (node.attention_use_padding_mask ? 2u : 0u) +
        (node.attention_use_ragged_offsets ? 2u : 0u) + (node.attention_use_paged_kv_cache ? 2u : 0u) +
        (node.attention_dropout_probability > 0.0f ? 2u : 0u) + (node.attention_use_fp8_forward_scaling ? 8u : 0u);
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
    if (has_fp8_tensor && !node.attention_use_fp8_forward_scaling) {
        throw std::runtime_error(
            "FP8 attention tensors require explicit FP8 forward scale/descale/amax inputs; use scaledDotProductAttentionFp8Forward().");
    }
    if (node.attention_use_bias) {
        if (node.alpha_node == UINT32_MAX) {
            throw std::runtime_error("Attention node marked as using bias but is missing the bias input.");
        }
        (void)validate_local_input(node.alpha_node, "bias");
    }
    if (node.attention_use_padding_mask) {
        if (node.attention_seq_len_q_node == UINT32_MAX || node.attention_seq_len_kv_node == UINT32_MAX) {
            throw std::runtime_error("Attention node marked as using padding mask but is missing q/kv sequence length inputs.");
        }
        const ExprNode& q_len = validate_local_input(node.attention_seq_len_q_node, "q_seq_len");
        const ExprNode& kv_len = validate_local_input(node.attention_seq_len_kv_node, "kv_seq_len");
        if (q_len.input_tensor_dtype.value() != DataType::INT32 || kv_len.input_tensor_dtype.value() != DataType::INT32) {
            throw std::runtime_error("Attention padding-mask sequence length inputs must be INT32 tensors.");
        }
    }
    if (node.attention_use_ragged_offsets) {
        if (node.attention_ragged_offset_q_node == UINT32_MAX || node.attention_ragged_offset_kv_node == UINT32_MAX) {
            throw std::runtime_error("Attention node marked as using ragged offsets but is missing q/kv ragged offset inputs.");
        }
        const ExprNode& q_offsets = validate_local_input(node.attention_ragged_offset_q_node, "q_ragged_offsets");
        const ExprNode& kv_offsets = validate_local_input(node.attention_ragged_offset_kv_node, "kv_ragged_offsets");
        if (!isCanonicalRowPartitionOffsetDataType(q_offsets.input_tensor_dtype.value()) ||
            !isCanonicalRowPartitionOffsetDataType(kv_offsets.input_tensor_dtype.value())) {
            throw std::runtime_error("Attention ragged row-partition inputs must be UINT32 or UINT64 tensors.");
        }
    }
    if (node.attention_use_paged_kv_cache) {
        if (node.attention_page_table_k_node == UINT32_MAX || node.attention_page_table_v_node == UINT32_MAX) {
            throw std::runtime_error("Attention node marked as using paged KV cache but is missing page-table inputs.");
        }
        const ExprNode& page_k = validate_local_input(node.attention_page_table_k_node, "page_table_k");
        const ExprNode& page_v = validate_local_input(node.attention_page_table_v_node, "page_table_v");
        if (page_k.input_tensor_dtype.value() != DataType::INT32 || page_v.input_tensor_dtype.value() != DataType::INT32) {
            throw std::runtime_error("Attention paged KV page-table inputs must be INT32 tensors.");
        }
    }
    if (node.attention_dropout_probability > 0.0f) {
        if (node.attention_dropout_seed_node == UINT32_MAX || node.attention_dropout_offset_node == UINT32_MAX) {
            throw std::runtime_error("Attention node marked as using dropout but is missing seed/offset inputs.");
        }
        const DataType seed_dtype = validate_local_dropout_scalar(node.attention_dropout_seed_node, "dropout_seed");
        const DataType offset_dtype = validate_local_dropout_scalar(node.attention_dropout_offset_node, "dropout_offset");
        if (seed_dtype != DataType::INT64 || offset_dtype != DataType::INT64) {
            throw std::runtime_error("Attention dropout seed/offset inputs must be INT64 tensors.");
        }
    }
    if (node.attention_use_fp8_forward_scaling) {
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
    if (node.attention_use_fp8_forward_scaling) {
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
    compiled->q_layout = node.attention_q_layout;
    compiled->k_layout = node.attention_k_layout;
    compiled->v_layout = node.attention_v_layout;
    compiled->o_layout = node.attention_o_layout;
    compiled->mask_kind = node.attention_mask_kind;
    compiled->diagonal_left_bound = node.attention_diagonal_left_bound;
    compiled->diagonal_right_bound = node.attention_diagonal_right_bound;
    compiled->attention_scale = node.attention_has_scale ? std::optional<float>(node.attention_scale) : std::nullopt;
    compiled->use_alibi_mask = node.attention_use_alibi_mask;
    compiled->use_bias = node.attention_use_bias;
    compiled->use_padding_mask = node.attention_use_padding_mask;
    compiled->use_ragged_offsets = node.attention_use_ragged_offsets;
    compiled->ragged_query_max_sequence_length = node.attention_ragged_query_max_sequence_length;
    compiled->ragged_kv_max_sequence_length = node.attention_ragged_kv_max_sequence_length;
    compiled->use_paged_kv_cache = node.attention_use_paged_kv_cache;
    compiled->paged_kv_max_sequence_length = node.attention_paged_kv_max_sequence_length;
    compiled->dropout_probability = node.attention_dropout_probability;
    compiled->use_fp8_forward_scaling = node.attention_use_fp8_forward_scaling;
    compiled->compute_dtype = node.compute_dtype.value();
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
        4u + (node.attention_use_bias ? 1u : 0u) + (node.attention_use_padding_mask ? 2u : 0u) +
        (node.attention_use_ragged_offsets ? 2u : 0u) + (node.attention_use_paged_kv_cache ? 2u : 0u) +
        (node.attention_dropout_probability > 0.0f ? 2u : 0u);
    if (expr.numInputs() != expected_attention_backward_inputs) {
        throw std::runtime_error(
            "Attention-backward stage input count mismatch for q/k/v/dO plus optional bias, optional q/kv sequence lengths, optional "
            "ragged offsets, optional paged-KV page tables, and optional dropout seed/offset.");
    }
    if (node.lhs == UINT32_MAX || node.rhs == UINT32_MAX || node.aux == UINT32_MAX || node.alpha_node == UINT32_MAX) {
        throw std::runtime_error("Attention-backward node is missing q/k/v/dO input(s).");
    }
    if (node.op == ExprOp::ATTENTION_BACKWARD_BIAS && !node.attention_use_bias) {
        throw std::runtime_error("Attention-backward dBias output requested for an unbiased attention node.");
    }
    if (node.attention_use_ragged_offsets && node.attention_use_bias && !experimentalCudnnRaggedBiasBackwardProbeEnabled()) {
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
    if (node.attention_use_bias) {
        if (node.beta_node == UINT32_MAX) {
            throw std::runtime_error("Attention-backward node marked as using bias but is missing the bias input.");
        }
        (void)validate_local_input(node.beta_node, "bias");
    }
    if (node.attention_use_padding_mask) {
        if (node.attention_seq_len_q_node == UINT32_MAX || node.attention_seq_len_kv_node == UINT32_MAX) {
            throw std::runtime_error("Attention-backward node marked as using padding mask but is missing q/kv sequence length inputs.");
        }
        const ExprNode& q_len = validate_local_input(node.attention_seq_len_q_node, "q_seq_len");
        const ExprNode& kv_len = validate_local_input(node.attention_seq_len_kv_node, "kv_seq_len");
        if (q_len.input_tensor_dtype.value() != DataType::INT32 || kv_len.input_tensor_dtype.value() != DataType::INT32) {
            throw std::runtime_error("Attention-backward padding-mask sequence length inputs must be INT32 tensors.");
        }
    }
    if (node.attention_use_ragged_offsets) {
        if (node.attention_ragged_offset_q_node == UINT32_MAX || node.attention_ragged_offset_kv_node == UINT32_MAX) {
            throw std::runtime_error("Attention-backward node marked as using ragged offsets but is missing q/kv ragged offset inputs.");
        }
        const ExprNode& q_offsets = validate_local_input(node.attention_ragged_offset_q_node, "q_ragged_offsets");
        const ExprNode& kv_offsets = validate_local_input(node.attention_ragged_offset_kv_node, "kv_ragged_offsets");
        if (!isCanonicalRowPartitionOffsetDataType(q_offsets.input_tensor_dtype.value()) ||
            !isCanonicalRowPartitionOffsetDataType(kv_offsets.input_tensor_dtype.value())) {
            throw std::runtime_error("Attention-backward ragged row-partition inputs must be UINT32 or UINT64 tensors.");
        }
    }
    if (node.attention_use_paged_kv_cache && !experimentalCudnnAttentionSupportSurfaceProbeEnabled()) {
        throw std::runtime_error(
            "Attention-backward with paged KV cache is not enabled; the paged KV path is inference-only until training semantics are "
            "defined.");
    }
    if (node.attention_dropout_probability > 0.0f) {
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
    compiled->q_layout = node.attention_q_layout;
    compiled->k_layout = node.attention_k_layout;
    compiled->v_layout = node.attention_v_layout;
    compiled->o_layout = node.attention_o_layout;
    compiled->mask_kind = node.attention_mask_kind;
    compiled->diagonal_left_bound = node.attention_diagonal_left_bound;
    compiled->diagonal_right_bound = node.attention_diagonal_right_bound;
    compiled->attention_scale = node.attention_has_scale ? std::optional<float>(node.attention_scale) : std::nullopt;
    compiled->use_alibi_mask = node.attention_use_alibi_mask;
    compiled->use_bias = node.attention_use_bias;
    compiled->use_padding_mask = node.attention_use_padding_mask;
    compiled->use_ragged_offsets = node.attention_use_ragged_offsets;
    compiled->ragged_query_max_sequence_length = node.attention_ragged_query_max_sequence_length;
    compiled->ragged_kv_max_sequence_length = node.attention_ragged_kv_max_sequence_length;
    compiled->use_paged_kv_cache = node.attention_use_paged_kv_cache;
    compiled->paged_kv_max_sequence_length = node.attention_paged_kv_max_sequence_length;
    compiled->dropout_probability = node.attention_dropout_probability;
    compiled->compute_dtype = node.compute_dtype.value();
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

}  // namespace ThorImplementation

#include "DeepLearning/Api/Layers/Learning/ScaledDotProductAttention.h"
#include "DeepLearning/Api/Layers/Learning/AttentionCore.h"
#include "DeepLearning/Api/Layers/Utility/SegmentedPrimitiveCommon.h"
#include "Utilities/TensorOperations/Ragged/RowPartitionDTypePolicy.h"

#include "Utilities/Expression/DropOutPostOp.h"
#include "Utilities/Expression/DynamicExpression.h"
#include "Utilities/Expression/FusedEquation.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <utility>

using DataType = ThorImplementation::DataType;
using json = nlohmann::json;

namespace {

constexpr const char* kQueryInputName = "query";
constexpr const char* kKeyInputName = "key";
constexpr const char* kValueInputName = "value";
constexpr const char* kBiasInputName = "bias";
constexpr const char* kQuerySequenceLengthsInputName = "query_sequence_lengths";
constexpr const char* kKeyValueSequenceLengthsInputName = "key_value_sequence_lengths";
constexpr const char* kQueryRaggedOffsetsInputName = "query_ragged_offsets";
constexpr const char* kKeyValueRaggedOffsetsInputName = "key_value_ragged_offsets";
constexpr const char* kDropoutSeedInputName = "__sdpa_dropout_seed";
constexpr const char* kDropoutOffsetInputName = "__sdpa_dropout_offset";
constexpr const char* kOutputName = "output";

std::string dtypeName(DataType dtype) {
    switch (dtype) {
        case DataType::FP16: return "fp16";
        case DataType::BF16: return "bf16";
        case DataType::FP32: return "fp32";
        case DataType::FP8_E4M3: return "fp8_e4m3";
        case DataType::FP8_E5M2: return "fp8_e5m2";
        default: return "dtype(" + std::to_string(static_cast<int>(dtype)) + ")";
    }
}

bool isAttentionStorageDType(DataType dtype) { return dtype == DataType::FP16 || dtype == DataType::BF16; }
bool isAttentionComputeDType(DataType dtype) { return dtype == DataType::FP32; }

std::string attentionTensorLayoutToString(ThorImplementation::AttentionTensorLayout value) {
    switch (value) {
        case ThorImplementation::AttentionTensorLayout::BHSD:
            return "bhsd";
        case ThorImplementation::AttentionTensorLayout::BSHD:
            return "bshd";
        default:
            throw std::runtime_error("Unknown ScaledDotProductAttention tensor layout value.");
    }
}

ThorImplementation::AttentionTensorLayout attentionTensorLayoutFromString(const std::string& value) {
    if (value == "bhsd")
        return ThorImplementation::AttentionTensorLayout::BHSD;
    if (value == "bshd")
        return ThorImplementation::AttentionTensorLayout::BSHD;
    throw std::runtime_error("Unknown ScaledDotProductAttention tensor layout: " + value);
}

std::string attentionMaskKindToString(ThorImplementation::AttentionMaskKind value) {
    switch (value) {
        case ThorImplementation::AttentionMaskKind::None:
            return "none";
        case ThorImplementation::AttentionMaskKind::CausalTopLeft:
            return "causal_top_left";
        case ThorImplementation::AttentionMaskKind::CausalBottomRight:
            return "causal_bottom_right";
        case ThorImplementation::AttentionMaskKind::SlidingWindowTopLeft:
            return "sliding_window_top_left";
        case ThorImplementation::AttentionMaskKind::SlidingWindowBottomRight:
            return "sliding_window_bottom_right";
    }
    throw std::runtime_error("Unknown ScaledDotProductAttention mask kind value.");
}

ThorImplementation::AttentionMaskKind attentionMaskKindFromString(const std::string& value) {
    if (value == "none")
        return ThorImplementation::AttentionMaskKind::None;
    if (value == "causal_top_left")
        return ThorImplementation::AttentionMaskKind::CausalTopLeft;
    if (value == "causal_bottom_right")
        return ThorImplementation::AttentionMaskKind::CausalBottomRight;
    if (value == "sliding_window_top_left")
        return ThorImplementation::AttentionMaskKind::SlidingWindowTopLeft;
    if (value == "sliding_window_bottom_right")
        return ThorImplementation::AttentionMaskKind::SlidingWindowBottomRight;
    throw std::runtime_error("Unknown ScaledDotProductAttention mask kind: " + value);
}

void requireRank3(const Thor::Tensor& tensor, const std::string& what) {
    if (!tensor.isInitialized()) {
        throw std::invalid_argument("ScaledDotProductAttention " + what + " tensor is not initialized.");
    }
    const std::vector<uint64_t> dims = tensor.getDimensions();
    if (dims.size() != 3) {
        throw std::invalid_argument("ScaledDotProductAttention " + what + " tensor must have rank 3 at the API level.");
    }
    for (uint64_t dim : dims) {
        if (dim == 0) {
            throw std::invalid_argument("ScaledDotProductAttention " + what + " tensor dimensions must be non-zero.");
        }
    }
}

void requireSequenceLengthsInput(const Thor::Tensor& tensor, const std::string& what) {
    if (!tensor.isInitialized()) {
        throw std::invalid_argument("ScaledDotProductAttention " + what + " tensor is not initialized.");
    }
    if (tensor.getDataType() != DataType::INT32) {
        throw std::invalid_argument("ScaledDotProductAttention " + what + " must have dtype int32.");
    }
    if (tensor.getDimensions() != std::vector<uint64_t>{1}) {
        throw std::invalid_argument("ScaledDotProductAttention " + what + " must have logical shape [1].");
    }
}

void requireRaggedOffsetsInput(const Thor::Tensor& tensor, const std::string& what, const Thor::RaggedTensor& ragged) {
    if (!tensor.isInitialized()) {
        throw std::invalid_argument("ScaledDotProductAttention " + what + " tensor is not initialized.");
    }
    if (!ThorImplementation::isCanonicalRowPartitionOffsetDataType(tensor.getDataType()) ||
        tensor.getDataType() != ragged.getOffsetsDataType()) {
        throw std::invalid_argument("ScaledDotProductAttention " + what + " must have the canonical partition offset dtype.");
    }
    if (tensor != ragged.getRowPartitionToken()) {
        throw std::invalid_argument("ScaledDotProductAttention " + what + " must reference the input's canonical partition token.");
    }
    if (!ragged.hasMaxValuesPerRow() || ragged.getValuesDimensions().front() != ragged.getMaxValuesPerRow() ||
        tensor.getDimensions() != std::vector<uint64_t>{1}) {
        throw std::invalid_argument("ScaledDotProductAttention " + what +
                                    " requires logical [M,...] values and a [1] partition token.");
    }
}

struct LogicalAttentionDims {
    uint64_t heads;
    uint64_t sequence;
    uint64_t head_dim;
};

LogicalAttentionDims logicalDims(const std::vector<uint64_t>& dims, ThorImplementation::AttentionTensorLayout layout) {
    if (layout == ThorImplementation::AttentionTensorLayout::BHSD) {
        return {dims.at(0), dims.at(1), dims.at(2)};
    }
    if (layout == ThorImplementation::AttentionTensorLayout::BSHD) {
        return {dims.at(1), dims.at(0), dims.at(2)};
    }
    throw std::invalid_argument("ScaledDotProductAttention API layer only supports BHSD or BSHD tensor layouts.");
}

LogicalAttentionDims runtimeLogicalDims(const std::vector<uint64_t>& dims, ThorImplementation::AttentionTensorLayout layout) {
    if (dims.size() == 3) {
        if (layout != ThorImplementation::AttentionTensorLayout::BSHD) {
            throw std::runtime_error("Canonical packed ragged ScaledDotProductAttention runtime tensors require BSHD/token-major layout.");
        }
        return {dims.at(1), dims.at(0), dims.at(2)};
    }
    if (dims.size() != 4) {
        throw std::runtime_error("ScaledDotProductAttention runtime tensors must use dense rank-4 or packed ragged rank-3 storage.");
    }
    if (layout == ThorImplementation::AttentionTensorLayout::BHSD) {
        return {dims.at(1), dims.at(2), dims.at(3)};
    }
    if (layout == ThorImplementation::AttentionTensorLayout::BSHD) {
        return {dims.at(2), dims.at(1), dims.at(3)};
    }
    throw std::runtime_error("ScaledDotProductAttention runtime only supports BHSD or BSHD tensor layouts.");
}

bool isAllowedApiBiasDims(const std::vector<uint64_t>& dims, const LogicalAttentionDims& qDims, const LogicalAttentionDims& kDims) {
    // API tensors exclude the runtime batch dimension, so cuDNN's score-bias broadcast surface
    // [1|B,1|Hq,1|Sq,1|Skv] is represented here as [1|Hq,1|Sq,1|Skv].
    return dims.size() == 3 && (dims[0] == 1 || dims[0] == qDims.heads) &&
           (dims[1] == qDims.sequence || dims[1] == 1) && (dims[2] == kDims.sequence || dims[2] == 1);
}

std::vector<uint64_t> outputDims(uint64_t query_heads,
                                 uint64_t query_sequence,
                                 uint64_t value_dim,
                                 ThorImplementation::AttentionTensorLayout layout) {
    if (layout == ThorImplementation::AttentionTensorLayout::BHSD) {
        return {query_heads, query_sequence, value_dim};
    }
    if (layout == ThorImplementation::AttentionTensorLayout::BSHD) {
        return {query_sequence, query_heads, value_dim};
    }
    throw std::invalid_argument("ScaledDotProductAttention API layer only supports BHSD or BSHD tensor layouts.");
}

std::vector<std::string> attentionInputNames(bool useBias,
                                                   bool useSequenceLengths,
                                                   bool queryRagged,
                                                   bool keyValueRagged) {
    std::vector<std::string> names = {kQueryInputName, kKeyInputName, kValueInputName};
    if (useBias) {
        names.push_back(kBiasInputName);
    }
    if (useSequenceLengths) {
        names.push_back(kQuerySequenceLengthsInputName);
        names.push_back(kKeyValueSequenceLengthsInputName);
    }
    if (queryRagged) {
        names.push_back(kQueryRaggedOffsetsInputName);
    }
    if (keyValueRagged) {
        names.push_back(kKeyValueRaggedOffsetsInputName);
    }
    return names;
}

Thor::CustomLayer::TensorMap attentionInputInterface(const Thor::Tensor& queryInput,
                                                     const Thor::Tensor& keyInput,
                                                     const Thor::Tensor& valueInput,
                                                     const std::optional<Thor::Tensor>& biasInput,
                                                     const std::optional<Thor::Tensor>& querySequenceLengthsInput,
                                                     const std::optional<Thor::Tensor>& keyValueSequenceLengthsInput,
                                                     const std::optional<Thor::Tensor>& queryRaggedOffsetsInput,
                                                     const std::optional<Thor::Tensor>& keyValueRaggedOffsetsInput) {
    Thor::CustomLayer::TensorMap interface{{kQueryInputName, queryInput}, {kKeyInputName, keyInput}, {kValueInputName, valueInput}};
    if (biasInput.has_value()) {
        interface.emplace(kBiasInputName, biasInput.value());
    }
    if (querySequenceLengthsInput.has_value()) {
        interface.emplace(kQuerySequenceLengthsInputName, querySequenceLengthsInput.value());
        interface.emplace(kKeyValueSequenceLengthsInputName, keyValueSequenceLengthsInput.value());
    }
    if (queryRaggedOffsetsInput.has_value()) {
        interface.emplace(kQueryRaggedOffsetsInputName, queryRaggedOffsetsInput.value());
    }
    if (keyValueRaggedOffsetsInput.has_value()) {
        interface.emplace(kKeyValueRaggedOffsetsInputName, keyValueRaggedOffsetsInput.value());
    }
    return interface;
}

// A ragged stamp's shapes: B, and each ragged operand's packed capacity T and its [H, D].
struct RaggedStampShapes {
    uint64_t batch = 0;
    std::vector<uint64_t> query;  // [T_q, H_q, D] when q is ragged, else empty
    std::vector<uint64_t> key;    // [T_kv, H_kv, D] when k and v are ragged, else empty
    std::vector<uint64_t> value;  // [T_kv, H_kv, D_v] likewise
    uint64_t valueHeadDim = 0;    // v's D, ragged or dense
};

// The layer's attention. A ragged side needs its stamp's shapes (`raggedShapes`), so a ragged expression is built when
// the layer is stamped; a dense one is built once, as the serialized definition.
ThorImplementation::Expression makeAttentionOutputExpression(bool useBias,
                                                              bool useSequenceLengths,
                                                              bool queryRagged,
                                                              bool keyValueRagged,
                                                              uint64_t queryMaxSequenceLength,
                                                              uint64_t keyValueMaxSequenceLength,
                                                              ThorImplementation::AttentionTensorLayout tensorLayout,
                                                              ThorImplementation::AttentionMaskKind maskKind,
                                                              int64_t diagonalLeftBound,
                                                              int64_t diagonalRightBound,
                                                              bool useAlibiMask,
                                                              std::optional<double> attentionScale,
                                                              float dropoutProbability,
                                                              DataType qkvDType,
                                                              DataType biasDType,
                                                              DataType queryRaggedOffsetDType,
                                                              DataType keyValueRaggedOffsetDType,
                                                              DataType computeDType,
                                                              DataType outputDType,
                                                              const std::optional<RaggedStampShapes>& raggedShapes) {
    using ThorImplementation::AttentionOptions;
    using ThorImplementation::Expression;

    AttentionOptions options;
    options.q_layout = tensorLayout;
    options.k_layout = tensorLayout;
    options.v_layout = tensorLayout;
    options.o_layout = tensorLayout;
    options.mask_kind = maskKind;
    options.diagonal_left_bound = diagonalLeftBound;
    options.diagonal_right_bound = diagonalRightBound;
    options.use_alibi_mask = useAlibiMask;
    options.compute_dtype = computeDType;
    options.output_dtype = outputDType;
    options.dropout_probability = dropoutProbability;
    if (attentionScale.has_value()) {
        options.attention_scale = static_cast<float>(attentionScale.value());
    }

    Expression q = Expression::input(kQueryInputName, qkvDType, qkvDType);
    Expression k = Expression::input(kKeyInputName, qkvDType, qkvDType);
    Expression v = Expression::input(kValueInputName, qkvDType, qkvDType);
    std::optional<Expression> bias;
    if (useBias) {
        bias = Expression::input(kBiasInputName, biasDType, biasDType);
    }
    Expression out = [&]() {
        Thor::AttentionCore::Operands operands;
        if (queryRagged || keyValueRagged) {
            if (!raggedShapes.has_value()) {
                throw std::logic_error("ScaledDotProductAttention builds a ragged attention only when stamped.");
            }
            const RaggedStampShapes& shapes = raggedShapes.value();
            auto partition = [&](uint64_t capacity, uint64_t maxPerRow, DataType offsetsDType) {
                return ThorImplementation::RowPartitionDescriptor(shapes.batch, capacity, offsetsDType, maxPerRow);
            };
            if (queryRagged) {
                Expression offsets = Expression::input(kQueryRaggedOffsetsInputName, queryRaggedOffsetDType, queryRaggedOffsetDType);
                operands.query = Thor::AttentionCore::raggedOperand(
                    q, offsets, partition(shapes.query[0], queryMaxSequenceLength, queryRaggedOffsetDType), qkvDType,
                    shapes.query[1], shapes.query[2]);
            } else {
                operands.query = q;
            }
            if (keyValueRagged) {
                Expression offsets =
                    Expression::input(kKeyValueRaggedOffsetsInputName, keyValueRaggedOffsetDType, keyValueRaggedOffsetDType);
                const auto kvPartition = partition(shapes.key[0], keyValueMaxSequenceLength, keyValueRaggedOffsetDType);
                operands.key_value = Thor::AttentionCore::RaggedKeyValue{
                    Thor::AttentionCore::raggedOperand(k, offsets, kvPartition, qkvDType, shapes.key[1], shapes.key[2]),
                    Thor::AttentionCore::raggedOperand(v, offsets, kvPartition, qkvDType, shapes.value[1], shapes.value[2])};
            } else {
                operands.key_value = Thor::AttentionCore::DenseKeyValue{k, v};
            }
            operands.value_head_dim = shapes.valueHeadDim;
        } else {
            operands.query = q;
            operands.key_value = Thor::AttentionCore::DenseKeyValue{k, v};
        }
        operands.score_bias = bias;
        if (useSequenceLengths) {
            operands.sequence_lengths = std::make_pair(
                Expression::input(kQuerySequenceLengthsInputName, DataType::INT32, DataType::INT32),
                Expression::input(kKeyValueSequenceLengthsInputName, DataType::INT32, DataType::INT32));
        }
        if (dropoutProbability > 0.0f) {
            operands.dropout = std::make_pair(
                Expression::tensorRuntimeScalar(kDropoutSeedInputName, DataType::INT64, DataType::INT64),
                Expression::tensorRuntimeScalar(kDropoutOffsetInputName, DataType::INT64, DataType::INT64));
        }
        return Thor::AttentionCore::scaledDotProductAttention(operands, options);
    }();
    return out.withOutputDType(outputDType);
}

ThorImplementation::DynamicExpression makeAttentionExpression(bool useBias,
                                                              bool useSequenceLengths,
                                                              bool queryRagged,
                                                              bool keyValueRagged,
                                                              uint64_t queryMaxSequenceLength,
                                                              uint64_t keyValueMaxSequenceLength,
                                                              ThorImplementation::AttentionTensorLayout tensorLayout,
                                                              ThorImplementation::AttentionMaskKind maskKind,
                                                              int64_t diagonalLeftBound,
                                                              int64_t diagonalRightBound,
                                                              bool useAlibiMask,
                                                              std::optional<double> attentionScale,
                                                              float dropoutProbability,
                                                              std::optional<int64_t> dropoutSeed,
                                                              std::shared_ptr<ThorImplementation::StampSeedsByDevice> dropoutStampSeeds,
                                                              int64_t dropoutOffset,
                                                              DataType qkvDType,
                                                              DataType biasDType,
                                                              DataType queryRaggedOffsetDType,
                                                              DataType keyValueRaggedOffsetDType,
                                                              DataType computeDType,
                                                              DataType outputDType) {
    using ThorImplementation::DynamicExpression;
    using ThorImplementation::DynamicExpressionBuild;
    using ThorImplementation::FusedEquation;
    using ThorImplementation::Tensor;

    const bool useRaggedOffsets = queryRagged || keyValueRagged;
    auto buildOutput = [=](const std::optional<RaggedStampShapes>& raggedShapes) {
        return makeAttentionOutputExpression(useBias,
                                             useSequenceLengths,
                                             queryRagged,
                                             keyValueRagged,
                                             queryMaxSequenceLength,
                                             keyValueMaxSequenceLength,
                                             tensorLayout,
                                             maskKind,
                                             diagonalLeftBound,
                                             diagonalRightBound,
                                             useAlibiMask,
                                             attentionScale,
                                             dropoutProbability,
                                             qkvDType,
                                             biasDType,
                                             queryRaggedOffsetDType,
                                             keyValueRaggedOffsetDType,
                                             computeDType,
                                             outputDType,
                                             raggedShapes);
    };
    // A ragged attention depends on its stamp's batch and capacities, so it is built when stamped and has no
    // batch-free definition.
    std::shared_ptr<const ThorImplementation::ExpressionDefinition> serializedDefinition =
        useRaggedOffsets ? nullptr
                         : std::make_shared<ThorImplementation::ExpressionDefinition>(
                               ThorImplementation::ExpressionDefinition::fromOutputs(
                                   ThorImplementation::Expression::outputs({{kOutputName, buildOutput(std::nullopt)}})));
    std::vector<std::string> expectedInputs =
        attentionInputNames(useBias, useSequenceLengths, queryRagged, keyValueRagged);

    return DynamicExpression(
        expectedInputs,
        {kOutputName},
        [serializedDefinition,
         buildOutput,
         useSequenceLengths,
         queryRagged,
         keyValueRagged,
         queryMaxSequenceLength,
         keyValueMaxSequenceLength,
         useRaggedOffsets,
         tensorLayout,
         dropoutProbability,
         dropoutSeed,
         dropoutStampSeeds,
         dropoutOffset,
         queryRaggedOffsetDType,
         keyValueRaggedOffsetDType](const DynamicExpression::TensorMap& inputs,
                                    const DynamicExpression::TensorMap& outputs,
                                    Stream& stream) -> DynamicExpressionBuild {
            const Tensor& query = inputs.at(kQueryInputName);
            const Tensor& key = inputs.at(kKeyInputName);
            const Tensor& value = inputs.at(kValueInputName);
            const auto queryDims = query.getDimensions();
            const auto keyDims = key.getDimensions();
            const auto valueDims = value.getDimensions();

            auto requireRuntimeDomain = [&](const Tensor& tensor, bool ragged, const char* what) {
                const auto dims = tensor.getDimensions();
                if (ragged) {
                    if (dims.size() != 3 || dims[0] == 0) {
                        throw std::runtime_error(std::string("Canonical ragged ScaledDotProductAttention runtime ") + what +
                                                 " tensor must use packed [T,H,D] storage.");
                    }
                } else if (dims.size() != 4 || dims[0] == 0) {
                    throw std::runtime_error(std::string("Dense ScaledDotProductAttention runtime ") + what +
                                             " tensor must include batch and have rank 4.");
                }
            };
            requireRuntimeDomain(query, queryRagged, "query");
            requireRuntimeDomain(key, keyValueRagged, "key");
            requireRuntimeDomain(value, keyValueRagged, "value");

            uint64_t batch = 0;
            if (!queryRagged) {
                batch = queryDims[0];
            } else {
                const Tensor& queryOffsets = inputs.at(kQueryRaggedOffsetsInputName);
                if (!ThorImplementation::isCanonicalRowPartitionOffsetDataType(queryOffsets.getDataType())) {
                    throw std::runtime_error("ScaledDotProductAttention query_ragged_offsets dtype must be UINT32 or UINT64.");
                }
                if (queryOffsets.getDimensions().size() != 1 || queryOffsets.getTotalNumElements() < 2) {
                    throw std::runtime_error("ScaledDotProductAttention query_ragged_offsets must have canonical shape [batch+1].");
                }
                batch = queryOffsets.getTotalNumElements() - 1;
            }
            if (batch == 0) {
                throw std::runtime_error("ScaledDotProductAttention runtime batch size must be non-zero.");
            }
            if (!keyValueRagged && keyDims[0] != batch) {
                throw std::runtime_error("ScaledDotProductAttention dense key/value batch size must match the query batch size.");
            }
            if (!keyValueRagged && valueDims[0] != batch) {
                throw std::runtime_error("ScaledDotProductAttention dense value batch size must match the query batch size.");
            }

            const LogicalAttentionDims queryLogicalDims = runtimeLogicalDims(queryDims, tensorLayout);
            const LogicalAttentionDims keyValueLogicalDims = runtimeLogicalDims(keyDims, tensorLayout);

            DynamicExpression::TensorMap stampInputs = inputs;
            auto normalizeSequenceLengths = [&](const char* name) {
                Tensor seq = inputs.at(name);
                if (seq.getDataType() != DataType::INT32) {
                    throw std::runtime_error(std::string("ScaledDotProductAttention ") + name + " dtype must be INT32.");
                }
                const auto seqDims = seq.getDimensions();
                if (seqDims == std::vector<uint64_t>{batch, 1}) {
                    seq.reshape({batch});
                } else if (seqDims != std::vector<uint64_t>{batch}) {
                    throw std::runtime_error(std::string("ScaledDotProductAttention ") + name + " shape must be [batch] or [batch, 1].");
                }
                stampInputs[name] = std::move(seq);
            };
            auto normalizeRaggedOffsets = [&](const char* name, DataType expectedDType) -> Tensor {
                Tensor offsets = inputs.at(name);
                if (!ThorImplementation::isCanonicalRowPartitionOffsetDataType(offsets.getDataType()) ||
                    offsets.getDataType() != expectedDType) {
                    throw std::runtime_error(std::string("ScaledDotProductAttention ") + name +
                                             " dtype must match its canonical UINT32/UINT64 API row-partition dtype.");
                }
                if (offsets.getDimensions() != std::vector<uint64_t>{batch + 1}) {
                    throw std::runtime_error(std::string("ScaledDotProductAttention ") + name + " must have canonical shape [batch+1].");
                }
                return offsets;
            };

            if (useSequenceLengths) {
                normalizeSequenceLengths(kQuerySequenceLengthsInputName);
                normalizeSequenceLengths(kKeyValueSequenceLengthsInputName);
            }
            // A dense side beside a ragged one needs no partition here: the attention stage builds its uniform one.
            if (queryRagged) {
                (void)normalizeRaggedOffsets(kQueryRaggedOffsetsInputName, queryRaggedOffsetDType);
            }
            if (keyValueRagged) {
                (void)normalizeRaggedOffsets(kKeyValueRaggedOffsetsInputName, keyValueRaggedOffsetDType);
            }

            std::unordered_map<std::string, ThorImplementation::TensorScalarBinding> tensorScalarInputs;
            std::function<void(Stream&)> preForwardHook;
            if (dropoutProbability > 0.0f) {
                // A given seed, or this stamp's (one stamp a GPU).
                const int64_t seed = dropoutSeed.has_value()
                                         ? dropoutSeed.value()
                                         : dropoutStampSeeds->get(static_cast<int32_t>(query.getPlacement().getDeviceNum()));
                auto dropoutState = std::make_shared<ThorImplementation::DropOutRuntimeState>(seed, dropoutOffset, "ScaledDotProductAttention");
                dropoutState->setSequenceAdvance(Thor::AttentionCore::dropoutOffsetAdvance(
                    batch,
                    queryLogicalDims.heads,
                    queryRagged ? queryMaxSequenceLength : queryLogicalDims.sequence,
                    keyValueRagged ? keyValueMaxSequenceLength : keyValueLogicalDims.sequence,
                    "ScaledDotProductAttention"));
                tensorScalarInputs[kDropoutSeedInputName] = dropoutState->seedBinding(query.getPlacement());
                tensorScalarInputs[kDropoutOffsetInputName] = dropoutState->sequenceBinding(query.getPlacement());
                preForwardHook = [dropoutState](Stream& runStream) { dropoutState->uploadForForward(runStream); };
            }

            std::shared_ptr<FusedEquation> equation;
            if (useRaggedOffsets) {
                RaggedStampShapes shapes;
                shapes.batch = batch;
                if (queryRagged) shapes.query = queryDims;
                if (keyValueRagged) {
                    shapes.key = keyDims;
                    shapes.value = valueDims;
                }
                shapes.valueHeadDim = valueDims.back();
                equation = std::make_shared<FusedEquation>(FusedEquation::compile(
                    ThorImplementation::Expression::outputs({{kOutputName, buildOutput(shapes)}}).physicalOutputs(),
                    stream.getGpuNum()));
            } else {
                equation = std::make_shared<FusedEquation>(FusedEquation::compile(serializedDefinition->outputs, stream.getGpuNum()));
            }
            return DynamicExpressionBuild{
                std::move(equation),
                std::move(stampInputs),
                std::move(tensorScalarInputs),
                outputs,
                {},
                std::move(preForwardHook),
            };
        },
        serializedDefinition);
}

}  // namespace

namespace Thor {

void ScaledDotProductAttention::Builder::verifyConfig() const {
    if (!_network.has_value()) {
        throw std::invalid_argument("ScaledDotProductAttention::Builder requires network().");
    }
    if (!_queryInput.has_value() || !_keyInput.has_value() || !_valueInput.has_value()) {
        throw std::invalid_argument("ScaledDotProductAttention::Builder requires queryInput(), keyInput(), and valueInput(), or selfInput().");
    }

    requireRank3(_queryInput.value(), "query");
    requireRank3(_keyInput.value(), "key");
    requireRank3(_valueInput.value(), "value");

    const auto layout = _tensorLayout.value_or(ThorImplementation::AttentionTensorLayout::BHSD);
    const auto qDims = logicalDims(_queryInput->getDimensions(), layout);
    const auto kDims = logicalDims(_keyInput->getDimensions(), layout);
    const auto vDims = logicalDims(_valueInput->getDimensions(), layout);

    if (_queryInput->getDataType() != _keyInput->getDataType() || _queryInput->getDataType() != _valueInput->getDataType()) {
        throw std::invalid_argument("ScaledDotProductAttention query/key/value tensors must have the same dtype.");
    }
    // No FP8: cuDNN's FP8 attention scales tensor-wide, and Thor's scaled FP8 is block-scaled only.
    if (!isAttentionStorageDType(_queryInput->getDataType())) {
        throw std::invalid_argument("ScaledDotProductAttention query/key/value dtype must be fp16 or bf16. Got " +
                                    dtypeName(_queryInput->getDataType()) + ".");
    }

    if (qDims.head_dim != kDims.head_dim) {
        throw std::invalid_argument("ScaledDotProductAttention query and key head_dim must match.");
    }
    if (kDims.heads != vDims.heads) {
        throw std::invalid_argument("ScaledDotProductAttention key and value head counts must match.");
    }
    if (kDims.sequence != vDims.sequence) {
        throw std::invalid_argument("ScaledDotProductAttention key and value sequence lengths must match.");
    }
    if (qDims.heads % kDims.heads != 0) {
        throw std::invalid_argument("ScaledDotProductAttention query head count must be a multiple of key/value head count for MHA/GQA/MQA.");
    }

    const bool useSequenceLengths = _querySequenceLengthsInput.has_value() || _keyValueSequenceLengthsInput.has_value();
    const bool queryRagged = _queryRaggedInput.has_value();
    const bool keyValueRagged = _keyRaggedInput.has_value();
    const bool useRaggedOffsets = queryRagged || keyValueRagged;
    if (_querySequenceLengthsInput.has_value() != _keyValueSequenceLengthsInput.has_value()) {
        throw std::invalid_argument(
            "ScaledDotProductAttention requires both querySequenceLengthsInput and keyValueSequenceLengthsInput, or sequenceLengthsInput().");
    }
    if (_valueRaggedInput.has_value() != keyValueRagged) {
        throw std::invalid_argument("ScaledDotProductAttention key and value inputs must both be dense or both be RaggedTensor inputs.");
    }
    if (_queryRaggedOffsetsInput.has_value() != queryRagged || _keyValueRaggedOffsetsInput.has_value() != keyValueRagged) {
        throw std::invalid_argument(
            "ScaledDotProductAttention internal canonical ragged metadata does not match the public Q/KV input domains.");
    }
    if (useSequenceLengths) {
        requireSequenceLengthsInput(_querySequenceLengthsInput.value(), "querySequenceLengthsInput");
        requireSequenceLengthsInput(_keyValueSequenceLengthsInput.value(), "keyValueSequenceLengthsInput");
    }
    if (queryRagged) {
        requireRaggedOffsetsInput(
            _queryRaggedOffsetsInput.value(), "queryRaggedOffsetsInput", _queryRaggedInput.value());
    }
    if (keyValueRagged) {
        requireRaggedOffsetsInput(
            _keyValueRaggedOffsetsInput.value(), "keyValueRaggedOffsetsInput", _keyRaggedInput.value());
    }
    if (useRaggedOffsets) {
        if (useSequenceLengths) {
            throw std::invalid_argument(
                "ScaledDotProductAttention RaggedTensor inputs already define sequence lengths; do not also provide sequenceLengthsInput.");
        }
        if (layout != ThorImplementation::AttentionTensorLayout::BSHD) {
            throw std::invalid_argument(
                "ScaledDotProductAttention mixed/ragged execution requires BSHD layout because packed row offsets count token-major [S,H,D] values.");
        }
    }

    const DataType computeDType = _computeDataType.value_or(DataType::FP32);
    if (!isAttentionComputeDType(computeDType)) {
        throw std::invalid_argument("ScaledDotProductAttention computeDataType must currently be fp32 for cuDNN SDPA training. Got " +
                                    dtypeName(computeDType) + ".");
    }

    const DataType outputDType = _outputDataType.value_or(_queryInput->getDataType());
    if (!isAttentionStorageDType(outputDType)) {
        throw std::invalid_argument("ScaledDotProductAttention outputDataType must be fp16 or bf16 for the current cuDNN training path. Got " +
                                    dtypeName(outputDType) + ".");
    }
    if (outputDType != _queryInput->getDataType()) {
        throw std::invalid_argument(
            "ScaledDotProductAttention query/key/value and output tensors must use the same FP16 or BF16 dtype. "
            "Thor will not insert hidden attention-stage conversions. input=" +
            dtypeName(_queryInput->getDataType()) + ", output=" + dtypeName(outputDType) + ".");
    }

    const auto maskKind = _maskKind.value_or(ThorImplementation::AttentionMaskKind::None);
    const bool useAlibi = _useAlibiMask.value_or(false);
    const int64_t rightBound = _diagonalRightBound.value_or(0);
    if (useAlibi && maskKind != ThorImplementation::AttentionMaskKind::CausalTopLeft &&
        maskKind != ThorImplementation::AttentionMaskKind::CausalBottomRight &&
        maskKind != ThorImplementation::AttentionMaskKind::SlidingWindowTopLeft &&
        maskKind != ThorImplementation::AttentionMaskKind::SlidingWindowBottomRight) {
        throw std::invalid_argument("ScaledDotProductAttention ALiBi requires a causal/sliding-window diagonal mask.");
    }
    if (useAlibi && rightBound != 0) {
        throw std::invalid_argument(
            "ScaledDotProductAttention ALiBi requires diagonalRightBound == 0 because cuDNN rejects ALiBi with positive right bounds.");
    }
    if (useAlibi && (maskKind == ThorImplementation::AttentionMaskKind::CausalBottomRight ||
                     maskKind == ThorImplementation::AttentionMaskKind::SlidingWindowBottomRight)) {
        throw std::invalid_argument(
            "ScaledDotProductAttention ALiBi cannot currently be combined with bottom-right/decode masks in cuDNN SDPA.");
    }

    if (_attentionScale.has_value() && (!std::isfinite(_attentionScale.value()) || _attentionScale.value() <= 0.0)) {
        throw std::invalid_argument("ScaledDotProductAttention attentionScale must be finite and positive.");
    }

    const float dropoutProbability = _dropoutProbability.value_or(0.0f);
    if (!std::isfinite(dropoutProbability) || dropoutProbability < 0.0f || dropoutProbability >= 1.0f) {
        throw std::invalid_argument("ScaledDotProductAttention dropoutProbability must be finite and in [0, 1).");
    }
    if (dropoutProbability > 0.0f && (maskKind == ThorImplementation::AttentionMaskKind::CausalBottomRight ||
                                      maskKind == ThorImplementation::AttentionMaskKind::SlidingWindowBottomRight)) {
        throw std::invalid_argument("ScaledDotProductAttention dropout cannot currently be combined with bottom-right/decode masks in cuDNN SDPA.");
    }
    if (dropoutProbability > 0.0f && _dropoutOffset.value_or(0) < 0) {
        throw std::invalid_argument("ScaledDotProductAttention dropoutOffset must be non-negative when dropout is enabled.");
    }
    if (_biasInput.has_value()) {
        requireRank3(_biasInput.value(), "bias");
        const auto biasDims = _biasInput->getDimensions();
        if (!isAllowedApiBiasDims(biasDims, qDims, kDims)) {
            throw std::invalid_argument(
                "ScaledDotProductAttention additive bias dimensions must be [1|query_heads, 1|query_sequence, 1|key_sequence] at the API level.");
        }
        if (_biasInput->getDataType() != computeDType) {
            throw std::invalid_argument(
                "ScaledDotProductAttention additive bias dtype must match attention computeDataType for the current cuDNN wrapper contract.");
        }
        if (maskKind == ThorImplementation::AttentionMaskKind::CausalBottomRight ||
            maskKind == ThorImplementation::AttentionMaskKind::SlidingWindowBottomRight) {
            throw std::invalid_argument(
                "ScaledDotProductAttention bottom-right/decode masks cannot currently be combined with additive bias in cuDNN SDPA.");
        }
    }
}

std::shared_ptr<ThorImplementation::TrainableLayer> ScaledDotProductAttention::createPhysicalLayer(
    ThorImplementation::DynamicExpression expression,
    std::vector<std::string> physicalInputNames,
    std::vector<std::string> physicalOutputNames,
    ThorImplementation::TensorPlacement placement,
    const std::vector<std::shared_ptr<ThorImplementation::PhysicalParameter>>& physicalParameters,
    bool inferenceOnly,
    int64_t stampedId,
    std::vector<ThorImplementation::CustomLayer::DeclaredOutputDescriptor> declaredOutputDescriptors,
    bool usesBatchValidity,
    bool requiresFullBatch,
    std::vector<bool> inputDimensionsIncludeBatch,
    std::optional<uint32_t> fixedBatchCapacity) const {
    // An unset dropout seed: this stamp's, from the network's seed (Layer::stampRandomSeed), for the prepare to read.
    if (!dropoutSeed.has_value() && dropoutStampSeeds != nullptr) {
        dropoutStampSeeds->set(static_cast<int32_t>(placement.getDeviceNum()), stampRandomSeed("sdpa_dropout"));
    }
    if (queryRaggedInput.has_value()) {
        // Port indices belong to this placement's physical input interface.
        // Never infer B from the logical [1] token or the packed values length.
        auto requiredPort = [&](const std::string& name) -> uint32_t {
            const auto it = std::find(physicalInputNames.begin(), physicalInputNames.end(), name);
            if (it == physicalInputNames.end()) {
                throw std::runtime_error("SDPA is missing physical input port '" + name + "'.");
            }
            return static_cast<uint32_t>(std::distance(physicalInputNames.begin(), it));
        };
        if (declaredOutputDescriptors.size() != 1 || physicalOutputNames != std::vector<std::string>{"output"}) {
            throw std::runtime_error("SDPA requires exactly one declared output.");
        }
        const uint64_t mQ = queryRaggedInput->getMaxValuesPerRow();
        auto& output = declaredOutputDescriptors.front();
        if (output.featureDimensions.empty() || output.featureDimensions.front() != mQ || !output.dimensionsIncludeBatch) {
            throw std::runtime_error("SDPA output must have Q's semantic M and packed-values marker.");
        }
        ThorImplementation::CustomLayer::PackedRaggedOutputGeometry geometry;
        geometry.offsetsPort = requiredPort("query_ragged_offsets");
        geometry.maxValuesPerRow = mQ;
        geometry.raggedInputs.push_back(
            {requiredPort("query"), geometry.offsetsPort, mQ});
        if (keyRaggedInput.has_value()) {
            const uint32_t kvOffsetsPort = requiredPort("key_value_ragged_offsets");
            const uint64_t mKv = keyRaggedInput->getMaxValuesPerRow();
            geometry.raggedInputs.push_back({requiredPort("key"), kvOffsetsPort, mKv});
            geometry.raggedInputs.push_back({requiredPort("value"), kvOffsetsPort, mKv});
        }
        // The physical implementation's opt-in policy resolves [B*M_q,H,D_v]
        // during connection. Ordinary fixed/packed output behavior is unchanged.
        output.dimensionsIncludeBatch = false;
        output.packedRaggedByPartition = std::move(geometry);
    }
    return CustomLayer::createPhysicalLayer(std::move(expression),
                                            std::move(physicalInputNames),
                                            std::move(physicalOutputNames),
                                            placement,
                                            physicalParameters,
                                            inferenceOnly,
                                            stampedId,
                                            std::move(declaredOutputDescriptors),
                                            usesBatchValidity,
                                            requiresFullBatch,
                                            std::move(inputDimensionsIncludeBatch),
                                            fixedBatchCapacity);
}

ScaledDotProductAttention ScaledDotProductAttention::Builder::build() {
    const bool queryRagged = _queryRaggedInput.has_value();
    const bool keyValueRagged = _keyRaggedInput.has_value() || _valueRaggedInput.has_value();
    if (_keyRaggedInput.has_value() != _valueRaggedInput.has_value()) {
        throw std::invalid_argument("ScaledDotProductAttention key and value inputs must both be dense or both be RaggedTensor inputs.");
    }
    if (queryRagged) {
        if (_queryInput.has_value()) {
            throw std::invalid_argument("ScaledDotProductAttention query cannot be provided as both Tensor and RaggedTensor.");
        }
        _queryInput = _queryRaggedInput->getValues();
        _queryRaggedOffsetsInput = _queryRaggedInput->getRowPartitionToken();
    }
    if (keyValueRagged) {
        if (_keyInput.has_value() || _valueInput.has_value()) {
            throw std::invalid_argument("ScaledDotProductAttention key/value cannot be provided as both Tensor and RaggedTensor.");
        }
        if (!_keyRaggedInput->sharesPartitionWith(_valueRaggedInput.value()) ||
            _keyRaggedInput->getMaxValuesPerRow() != _valueRaggedInput->getMaxValuesPerRow()) {
            throw std::invalid_argument("ScaledDotProductAttention ragged key and value inputs must share one logical row partition and semantic M.");
        }
        _keyInput = _keyRaggedInput->getValues();
        _valueInput = _valueRaggedInput->getValues();
        _keyValueRaggedOffsetsInput = _keyRaggedInput->getRowPartitionToken();
    }
    const bool anyRaggedInput = queryRagged || keyValueRagged;
    if (!_tensorLayout.has_value()) {
        _tensorLayout = anyRaggedInput ? ThorImplementation::AttentionTensorLayout::BSHD
                                       : ThorImplementation::AttentionTensorLayout::BHSD;
    }
    if (!_maskKind.has_value()) {
        _maskKind = ThorImplementation::AttentionMaskKind::None;
    }
    if (!_diagonalLeftBound.has_value()) {
        _diagonalLeftBound = 0;
    }
    if (!_diagonalRightBound.has_value()) {
        _diagonalRightBound = 0;
    }
    if (!_useAlibiMask.has_value()) {
        _useAlibiMask = false;
    }
    if (!_dropoutProbability.has_value()) {
        _dropoutProbability = 0.0f;
    }
    // An unset dropout seed stays unset: each stamp's comes from the network's seed (createPhysicalLayer).
    if (!_dropoutOffset.has_value()) {
        _dropoutOffset = 0;
    }
    if (!_computeDataType.has_value()) {
        _computeDataType = DataType::FP32;
    }
    if (!_outputDataType.has_value() && _queryInput.has_value()) {
        _outputDataType = _queryInput->getDataType();
    }

    verifyConfig();

    const bool useSequenceLengths = _querySequenceLengthsInput.has_value();
    const auto qDims = logicalDims(_queryInput->getDimensions(), _tensorLayout.value());
    const auto kDims = logicalDims(_keyInput->getDimensions(), _tensorLayout.value());
    const auto vDims = logicalDims(_valueInput->getDimensions(), _tensorLayout.value());
    const uint64_t queryMaxSequenceLength =
        queryRagged && _queryRaggedInput->hasMaxValuesPerRow() ? _queryRaggedInput->getMaxValuesPerRow() : qDims.sequence;
    const uint64_t keyValueMaxSequenceLength =
        keyValueRagged && _keyRaggedInput->hasMaxValuesPerRow() ? _keyRaggedInput->getMaxValuesPerRow() : kDims.sequence;
    Tensor output(_outputDataType.value(), outputDims(qDims.heads, qDims.sequence, vDims.head_dim, _tensorLayout.value()));

    std::vector<std::string> inputNames =
        attentionInputNames(_biasInput.has_value(), useSequenceLengths, queryRagged, keyValueRagged);
    CustomLayer::TensorMap inputInterface = attentionInputInterface(_queryInput.value(),
                                                                    _keyInput.value(),
                                                                    _valueInput.value(),
                                                                    _biasInput,
                                                                    _querySequenceLengthsInput,
                                                                    _keyValueSequenceLengthsInput,
                                                                    _queryRaggedOffsetsInput,
                                                                    _keyValueRaggedOffsetsInput);

    auto dropoutStampSeeds = std::make_shared<ThorImplementation::StampSeedsByDevice>();
    ScaledDotProductAttention attention(makeAttentionExpression(_biasInput.has_value(),
                                                                useSequenceLengths,
                                                                queryRagged,
                                                                keyValueRagged,
                                                                queryMaxSequenceLength,
                                                                keyValueMaxSequenceLength,
                                                                _tensorLayout.value(),
                                                                _maskKind.value(),
                                                                _diagonalLeftBound.value(),
                                                                _diagonalRightBound.value(),
                                                                _useAlibiMask.value(),
                                                                _attentionScale,
                                                                _dropoutProbability.value(),
                                                                _dropoutSeed,
                                                                dropoutStampSeeds,
                                                                _dropoutOffset.value(),
                                                                _queryInput->getDataType(),
                                                                _biasInput.has_value() ? _biasInput->getDataType() : _computeDataType.value(),
                                                                _queryRaggedOffsetsInput.has_value() ? _queryRaggedOffsetsInput->getDataType()
                                                                                                    : ThorImplementation::kDefaultRowPartitionOffsetDataType,
                                                                _keyValueRaggedOffsetsInput.has_value() ? _keyValueRaggedOffsetsInput->getDataType()
                                                                                                        : ThorImplementation::kDefaultRowPartitionOffsetDataType,
                                                                _computeDataType.value(),
                                                                _outputDataType.value()),
                                                inputNames,
                                                {kOutputName},
                                                {inputInterface},
                                                {{{kOutputName, output}}},
                                                _tensorLayout.value(),
                                                _maskKind.value(),
                                                _diagonalLeftBound.value(),
                                                _diagonalRightBound.value(),
                                                _useAlibiMask.value(),
                                                _attentionScale,
                                                _dropoutProbability.value(),
                                                _dropoutSeed,
                                                dropoutStampSeeds,
                                                _dropoutOffset.value(),
                                                _querySequenceLengthsInput,
                                                _keyValueSequenceLengthsInput,
                                                _queryRaggedInput,
                                                _keyRaggedInput,
                                                _valueRaggedInput,
                                                _queryRaggedOffsetsInput,
                                                _keyValueRaggedOffsetsInput,
                                                _computeDataType.value(),
                                                _outputDataType.value());

    attention.addToNetwork(_network.value());
    return attention;
}

json ScaledDotProductAttention::architectureJson() const {
    json j;
    j["factory"] = Layer::Factory::Learning.value();
    j["version"] = getLayerVersion();
    j["layer_type"] = "scaled_dot_product_attention";
    j["layer_name"] = std::string("layer") + std::to_string(getId());

    j["tensor_layout"] = attentionTensorLayoutToString(tensorLayout);
    j["mask_kind"] = attentionMaskKindToString(maskKind);
    j["diagonal_left_bound"] = diagonalLeftBound;
    j["diagonal_right_bound"] = diagonalRightBound;
    j["use_alibi_mask"] = useAlibiMask;
    j["attention_scale"] = attentionScale.has_value() ? json(attentionScale.value()) : json(nullptr);
    j["dropout_probability"] = dropoutProbability;
    // null: the seed comes from the network's seed (Network::setSeed).
    j["dropout_seed"] = dropoutSeed.has_value() ? json(dropoutSeed.value()) : json(nullptr);
    j["dropout_offset"] = dropoutOffset;
    j["use_bias"] = getInputInterface().contains(kBiasInputName);
    j["use_sequence_lengths"] = querySequenceLengthsInput.has_value();
    j["use_ragged"] = queryRaggedInput.has_value() || keyRaggedInput.has_value();
    j["query_ragged"] = queryRaggedInput.has_value();
    j["key_value_ragged"] = keyRaggedInput.has_value();
    j["compute_data_type"] = computeDataType;
    j["output_data_type"] = outputDataType;
    j["parameters"] = json::object();

    const CustomLayer::TensorMap inputInterface = getInputInterface();
    j["query_input"] = inputInterface.at(kQueryInputName).architectureJson();
    j["key_input"] = inputInterface.at(kKeyInputName).architectureJson();
    j["value_input"] = inputInterface.at(kValueInputName).architectureJson();
    if (inputInterface.contains(kBiasInputName)) {
        j["bias_input"] = inputInterface.at(kBiasInputName).architectureJson();
    }
    if (querySequenceLengthsInput.has_value()) {
        j["query_sequence_lengths_input"] = querySequenceLengthsInput.value().architectureJson();
        j["key_value_sequence_lengths_input"] = keyValueSequenceLengthsInput.value().architectureJson();
    }
    // A ragged query side: the query and the output lie on the query's row partition. A ragged key/value side: the
    // key and the value lie on theirs.
    if (keyRaggedInput.has_value()) THOR_THROW_IF_FALSE(valueRaggedInput->sharesPartitionWith(keyRaggedInput.value()));
    Thor::SegmentedPrimitiveDetail::writeSideRowPartitions(
        j, {{"query_row_partition", queryRaggedInput}, {"key_value_row_partition", keyRaggedInput}});
    j["output"] = getOutput(kOutputName).architectureJson();
    return j;
}

json ScaledDotProductAttention::serialize(thor_file::TarWriter& archiveWriter,
                                          Stream stream,
                                          bool saveOptimizerState,
                                          ThorImplementation::StampedNetwork& stampedNetwork) const {
    (void)archiveWriter;
    (void)stream;
    (void)saveOptimizerState;
    (void)stampedNetwork;
    return architectureJson();
}

void ScaledDotProductAttention::deserialize(std::shared_ptr<thor_file::TarReader>& archiveReader, const json& j, Network* network) {
    const std::string version = j.at("version").get<std::string>();
    if (version != "1.0.0") {
        throw std::runtime_error("Unsupported version in ScaledDotProductAttention::deserialize: " + version);
    }
    if (j.at("layer_type").get<std::string>() != "scaled_dot_product_attention") {
        throw std::runtime_error("Layer type mismatch in ScaledDotProductAttention::deserialize: " + j.at("layer_type").get<std::string>());
    }

    // Each use_* flag (and query_ragged / key_value_ragged) adds its own tensor records; nothing else is optional.
    const bool useBias = j.at("use_bias").get<bool>();
    const bool useSequenceLengths = j.at("use_sequence_lengths").get<bool>();
    const bool queryRagged = j.at("query_ragged").get<bool>();
    const bool keyValueRagged = j.at("key_value_ragged").get<bool>();
    if (j.at("use_ragged").get<bool>() != (queryRagged || keyValueRagged)) {
        throw std::runtime_error("ScaledDotProductAttention use_ragged must equal query_ragged || key_value_ragged.");
    }
    // A ragged side adds its row partition index; either adds the row_partitions table.
    const size_t expectedKeys = 25 + (useBias ? 1 : 0) + (useSequenceLengths ? 2 : 0) + (queryRagged ? 1 : 0) +
                                (keyValueRagged ? 1 : 0) + (queryRagged || keyValueRagged ? 1 : 0);
    if (!j.is_object() || j.size() != expectedKeys || j.at("factory") != Layer::Factory::Learning.value()) {
        throw std::runtime_error("ScaledDotProductAttention record has unexpected or missing fields.");
    }
    if (!j.at("parameters").is_object() || !j.at("parameters").empty()) {
        throw std::runtime_error("ScaledDotProductAttention has no parameters.");
    }

    auto tensorFromReference = [&](const char* field) -> Tensor {
        return Thor::SegmentedPrimitiveDetail::readGraphTensor(j.at(field), network, "ScaledDotProductAttention");
    };
    auto optionalTensor = [&](bool present, const char* field) -> std::optional<Tensor> {
        if (!present) return std::nullopt;
        return tensorFromReference(field);
    };

    Tensor queryInput = tensorFromReference("query_input");
    Tensor keyInput = tensorFromReference("key_input");
    Tensor valueInput = tensorFromReference("value_input");
    std::optional<Tensor> biasInput = optionalTensor(useBias, "bias_input");
    std::optional<Tensor> querySequenceLengthsInput = optionalTensor(useSequenceLengths, "query_sequence_lengths_input");
    std::optional<Tensor> keyValueSequenceLengthsInput =
        optionalTensor(useSequenceLengths, "key_value_sequence_lengths_input");

    std::optional<RaggedTensor> queryRaggedInput = std::nullopt;
    std::optional<RaggedTensor> keyRaggedInput = std::nullopt;
    std::optional<RaggedTensor> valueRaggedInput = std::nullopt;
    std::optional<Tensor> queryRaggedOffsetsInput = std::nullopt;
    std::optional<Tensor> keyValueRaggedOffsetsInput = std::nullopt;
    const std::vector<std::optional<Tensor>> sideTokens = Thor::SegmentedPrimitiveDetail::readSideRowPartitions(
        j, {{"query_row_partition", queryRagged}, {"key_value_row_partition", keyValueRagged}}, network,
        "ScaledDotProductAttention");
    const std::optional<Tensor>& queryToken = sideTokens[0];
    const std::optional<Tensor>& keyValueToken = sideTokens[1];
    if (queryRagged) {
        queryRaggedInput =
            Thor::SegmentedPrimitiveDetail::onRowPartition(queryInput, queryToken.value(), "ScaledDotProductAttention");
        queryRaggedOffsetsInput = queryToken;
    }
    if (keyValueRagged) {
        keyRaggedInput =
            Thor::SegmentedPrimitiveDetail::onRowPartition(keyInput, keyValueToken.value(), "ScaledDotProductAttention");
        valueRaggedInput =
            Thor::SegmentedPrimitiveDetail::onRowPartition(valueInput, keyValueToken.value(), "ScaledDotProductAttention");
        if (keyRaggedInput->getMaxValuesPerRow() != valueRaggedInput->getMaxValuesPerRow()) {
            throw std::runtime_error("ScaledDotProductAttention deserialize ragged key/value inputs must have the same M.");
        }
        keyValueRaggedOffsetsInput = keyValueToken;
    }
    // The layer owns its output. A ragged query's output is [M, heads, value dim], with the query's M.
    Tensor output = Tensor::deserialize(j.at("output"), archiveReader.get());
    if (queryRagged) {
        const auto outputDims = output.getDimensions();
        const auto queryDims = queryInput.getDimensions();
        if (outputDims.size() != 3 || outputDims.front() != queryRaggedInput->getMaxValuesPerRow() ||
            outputDims.at(1) != queryDims.at(1) || outputDims.at(2) == 0) {
            throw std::runtime_error("ScaledDotProductAttention deserialize ragged output geometry is invalid.");
        }
    }

    const ThorImplementation::AttentionTensorLayout tensorLayout =
        attentionTensorLayoutFromString(j.at("tensor_layout").get<std::string>());
    if ((queryRagged || keyValueRagged) && tensorLayout != ThorImplementation::AttentionTensorLayout::BSHD) {
        throw std::runtime_error(
            "ScaledDotProductAttention deserialize mixed/ragged inputs require BSHD token-major layout.");
    }
    const ThorImplementation::AttentionMaskKind maskKind = attentionMaskKindFromString(j.at("mask_kind").get<std::string>());
    const int64_t diagonalLeftBound = j.at("diagonal_left_bound").get<int64_t>();
    const int64_t diagonalRightBound = j.at("diagonal_right_bound").get<int64_t>();
    const bool useAlibiMask = j.at("use_alibi_mask").get<bool>();
    std::optional<double> attentionScale = std::nullopt;
    if (!j.at("attention_scale").is_null()) {
        attentionScale = j.at("attention_scale").get<double>();
    }
    const float dropoutProbability = j.at("dropout_probability").get<float>();
    // null: the seed comes from the network's seed.
    std::optional<int64_t> dropoutSeed;
    if (!j.at("dropout_seed").is_null()) dropoutSeed = j.at("dropout_seed").get<int64_t>();
    const int64_t dropoutOffset = j.at("dropout_offset").get<int64_t>();
    auto dropoutStampSeeds = std::make_shared<ThorImplementation::StampSeedsByDevice>();
    const DataType computeDataType = j.at("compute_data_type").get<DataType>();
    const DataType outputDataType = j.at("output_data_type").get<DataType>();

    requireRank3(queryInput, "query");
    requireRank3(keyInput, "key");
    requireRank3(valueInput, "value");
    const auto qDims = logicalDims(queryInput.getDimensions(), tensorLayout);
    const auto kDims = logicalDims(keyInput.getDimensions(), tensorLayout);
    const auto vDims = logicalDims(valueInput.getDimensions(), tensorLayout);
    const uint64_t queryMaxSequenceLength =
        queryRagged && queryRaggedInput->hasMaxValuesPerRow() ? queryRaggedInput->getMaxValuesPerRow() : qDims.sequence;
    const uint64_t keyValueMaxSequenceLength =
        keyValueRagged && keyRaggedInput->hasMaxValuesPerRow() ? keyRaggedInput->getMaxValuesPerRow() : kDims.sequence;
    if (queryInput.getDataType() != keyInput.getDataType() || queryInput.getDataType() != valueInput.getDataType()) {
        throw std::runtime_error("ScaledDotProductAttention deserialize query/key/value tensors must have the same dtype.");
    }
    if (!isAttentionStorageDType(queryInput.getDataType())) {
        throw std::runtime_error("ScaledDotProductAttention deserialize query/key/value dtype must be fp16 or bf16.");
    }
    if (qDims.head_dim != kDims.head_dim || kDims.heads != vDims.heads || kDims.sequence != vDims.sequence) {
        throw std::runtime_error("ScaledDotProductAttention deserialize found inconsistent query/key/value dimensions.");
    }
    if (kDims.heads == 0 || qDims.heads % kDims.heads != 0) {
        throw std::runtime_error("ScaledDotProductAttention deserialize query head count must be a multiple of key/value head count.");
    }
    if (!isAttentionComputeDType(computeDataType) || !isAttentionStorageDType(outputDataType)) {
        throw std::runtime_error("ScaledDotProductAttention deserialize found unsupported compute/output dtype.");
    }
    if (attentionScale.has_value() && (!std::isfinite(attentionScale.value()) || attentionScale.value() <= 0.0)) {
        throw std::runtime_error("ScaledDotProductAttention deserialize attention_scale must be finite and positive.");
    }
    if (!std::isfinite(dropoutProbability) || dropoutProbability < 0.0f || dropoutProbability >= 1.0f) {
        throw std::runtime_error("ScaledDotProductAttention deserialize dropout_probability must be finite and in [0, 1).");
    }
    if (dropoutProbability > 0.0f && dropoutOffset < 0) {
        throw std::runtime_error("ScaledDotProductAttention deserialize dropout_offset must be non-negative when dropout is enabled.");
    }
    if (dropoutProbability > 0.0f && (maskKind == ThorImplementation::AttentionMaskKind::CausalBottomRight ||
                                      maskKind == ThorImplementation::AttentionMaskKind::SlidingWindowBottomRight)) {
        throw std::runtime_error("ScaledDotProductAttention deserialize dropout cannot be combined with bottom-right/decode masks.");
    }
    if (useAlibiMask && maskKind != ThorImplementation::AttentionMaskKind::CausalTopLeft &&
        maskKind != ThorImplementation::AttentionMaskKind::CausalBottomRight &&
        maskKind != ThorImplementation::AttentionMaskKind::SlidingWindowTopLeft &&
        maskKind != ThorImplementation::AttentionMaskKind::SlidingWindowBottomRight) {
        throw std::runtime_error("ScaledDotProductAttention deserialize ALiBi requires a causal/sliding-window diagonal mask.");
    }
    if (useAlibiMask && diagonalRightBound != 0) {
        throw std::runtime_error(
            "ScaledDotProductAttention deserialize ALiBi requires diagonal_right_bound == 0 because cuDNN rejects ALiBi with positive right bounds.");
    }
    if (useAlibiMask && (maskKind == ThorImplementation::AttentionMaskKind::CausalBottomRight ||
                         maskKind == ThorImplementation::AttentionMaskKind::SlidingWindowBottomRight)) {
        throw std::runtime_error("ScaledDotProductAttention deserialize ALiBi cannot be combined with bottom-right/decode masks.");
    }
    if (biasInput.has_value()) {
        requireRank3(biasInput.value(), "bias");
        if (!isAllowedApiBiasDims(biasInput->getDimensions(), qDims, kDims) || biasInput->getDataType() != computeDataType) {
            throw std::runtime_error("ScaledDotProductAttention deserialize found invalid additive bias tensor.");
        }
        if (maskKind == ThorImplementation::AttentionMaskKind::CausalBottomRight ||
            maskKind == ThorImplementation::AttentionMaskKind::SlidingWindowBottomRight) {
            throw std::runtime_error("ScaledDotProductAttention deserialize bottom-right/decode masks cannot be combined with additive bias.");
        }
    }
    if (querySequenceLengthsInput.has_value() != keyValueSequenceLengthsInput.has_value()) {
        throw std::runtime_error("ScaledDotProductAttention deserialize requires both query/key-value sequence lengths.");
    }
    if (queryRaggedOffsetsInput.has_value() != queryRagged || keyValueRaggedOffsetsInput.has_value() != keyValueRagged) {
        throw std::runtime_error("ScaledDotProductAttention deserialize row-partition metadata does not match the serialized Q/KV domains.");
    }
    if (querySequenceLengthsInput.has_value()) {
        requireSequenceLengthsInput(querySequenceLengthsInput.value(), "querySequenceLengthsInput");
        requireSequenceLengthsInput(keyValueSequenceLengthsInput.value(), "keyValueSequenceLengthsInput");
    }
    if ((queryRagged || keyValueRagged) && querySequenceLengthsInput.has_value()) {
        throw std::runtime_error(
            "ScaledDotProductAttention deserialize found redundant sequence lengths with canonical ragged row partitions.");
    }
    if (queryRagged) {
        requireRaggedOffsetsInput(
            queryRaggedOffsetsInput.value(), "queryRaggedOffsetsInput", queryRaggedInput.value());
    }
    if (keyValueRagged) {
        requireRaggedOffsetsInput(
            keyValueRaggedOffsetsInput.value(), "keyValueRaggedOffsetsInput", keyRaggedInput.value());
    }
    if (output.getDataType() != outputDataType || output.getDimensions() != outputDims(qDims.heads, qDims.sequence, vDims.head_dim, tensorLayout)) {
        throw std::runtime_error("ScaledDotProductAttention deserialize output tensor does not match configured output dtype/dimensions.");
    }

    std::vector<std::string> inputNames =
        attentionInputNames(biasInput.has_value(), useSequenceLengths, queryRagged, keyValueRagged);
    CustomLayer::TensorMap inputInterface = attentionInputInterface(queryInput,
                                                                    keyInput,
                                                                    valueInput,
                                                                    biasInput,
                                                                    querySequenceLengthsInput,
                                                                    keyValueSequenceLengthsInput,
                                                                    queryRaggedOffsetsInput,
                                                                    keyValueRaggedOffsetsInput);

    ScaledDotProductAttention layer(makeAttentionExpression(biasInput.has_value(),
                                                            useSequenceLengths,
                                                            queryRagged,
                                                            keyValueRagged,
                                                            queryMaxSequenceLength,
                                                            keyValueMaxSequenceLength,
                                                            tensorLayout,
                                                            maskKind,
                                                            diagonalLeftBound,
                                                            diagonalRightBound,
                                                            useAlibiMask,
                                                            attentionScale,
                                                            dropoutProbability,
                                                            dropoutSeed,
                                                            dropoutStampSeeds,
                                                            dropoutOffset,
                                                            queryInput.getDataType(),
                                                            biasInput.has_value() ? biasInput->getDataType() : computeDataType,
                                                            queryRaggedOffsetsInput.has_value() ? queryRaggedOffsetsInput->getDataType()
                                                                                              : ThorImplementation::kDefaultRowPartitionOffsetDataType,
                                                            keyValueRaggedOffsetsInput.has_value() ? keyValueRaggedOffsetsInput->getDataType()
                                                                                                  : ThorImplementation::kDefaultRowPartitionOffsetDataType,
                                                            computeDataType,
                                                            outputDataType),
                                    inputNames,
                                    {kOutputName},
                                    {inputInterface},
                                    {{{kOutputName, output}}},
                                    tensorLayout,
                                    maskKind,
                                    diagonalLeftBound,
                                    diagonalRightBound,
                                    useAlibiMask,
                                    attentionScale,
                                    dropoutProbability,
                                    dropoutSeed,
                                    dropoutStampSeeds,
                                    dropoutOffset,
                                    querySequenceLengthsInput,
                                    keyValueSequenceLengthsInput,
                                    queryRaggedInput,
                                    keyRaggedInput,
                                    valueRaggedInput,
                                    queryRaggedOffsetsInput,
                                    keyValueRaggedOffsetsInput,
                                    computeDataType,
                                    outputDataType);
    layer.addToNetwork(network);
}

}  // namespace Thor

namespace {
static const bool registeredScaledDotProductAttention = [] {
    Thor::TrainableLayer::register_layer("scaled_dot_product_attention", &Thor::ScaledDotProductAttention::deserialize);
    return true;
}();
}  // namespace

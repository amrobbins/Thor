#include "DeepLearning/Api/Layers/Learning/AttentionCore.h"

#include <limits>
#include <stdexcept>
#include <string>

namespace Thor::AttentionCore {

using ThorImplementation::AttentionExtraOperands;
using ThorImplementation::AttentionOptions;
using ThorImplementation::DataType;
using ThorImplementation::Expression;
using ThorImplementation::RaggedExpression;
using ThorImplementation::RaggedTensorDescriptor;
using ThorImplementation::RowPartitionDescriptor;

uint64_t checkedMul(uint64_t a, uint64_t b, const char* layer, const char* what) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
        throw std::invalid_argument(std::string(layer) + " " + what + " overflows uint64_t.");
    }
    return a * b;
}

uint64_t dropoutOffsetAdvance(
    uint64_t batch, uint64_t query_heads, uint64_t query_sequence, uint64_t key_value_sequence, const char* layer) {
    return checkedMul(checkedMul(batch, query_heads, layer, "dropout offset batch-head count"),
                      checkedMul(query_sequence, key_value_sequence, layer, "dropout offset score count"),
                      layer,
                      "dropout offset advance");
}

RaggedExpression raggedOperand(const Expression& values,
                               const Expression& offsets,
                               const RowPartitionDescriptor& partition,
                               DataType dtype,
                               uint64_t heads,
                               uint64_t head_dim) {
    const RaggedTensorDescriptor descriptor =
        partition.hasMaxValuesPerRow()
            ? RaggedTensorDescriptor(dtype,
                                     {heads, head_dim},
                                     partition.getBatchSize(),
                                     partition.getMaxTotalValues(),
                                     partition.getMaxValuesPerRow(),
                                     partition.getOffsetsDataType())
            : RaggedTensorDescriptor(
                  dtype, {heads, head_dim}, partition.getBatchSize(), partition.getMaxTotalValues(), partition.getOffsetsDataType());
    return RaggedExpression(values, offsets, descriptor);
}

Expression scaledDotProductAttention(const Operands& operands, AttentionOptions options) {
    if (std::holds_alternative<std::monostate>(operands.query) || std::holds_alternative<std::monostate>(operands.key_value)) {
        throw std::invalid_argument("Attention needs its query and its key and value.");
    }
    const auto* ragged_query = std::get_if<RaggedExpression>(&operands.query);
    const auto* ragged_key_value = std::get_if<RaggedKeyValue>(&operands.key_value);

    if (ragged_query != nullptr || ragged_key_value != nullptr) {
        if (operands.sequence_lengths.has_value()) {
            throw std::invalid_argument("Ragged attention takes its sequence lengths from its row partitions, not sequence-length inputs.");
        }
        AttentionExtraOperands extra;
        extra.score_bias = operands.score_bias;
        if (operands.dropout.has_value()) {
            extra.dropout_seed = operands.dropout->first;
            extra.dropout_offset = operands.dropout->second;
        }
        if (ragged_query != nullptr && ragged_key_value != nullptr) {
            return RaggedExpression::scaledDotProductAttention(
                       *ragged_query, ragged_key_value->k, ragged_key_value->v, std::move(options), extra)
                .getValues();
        }
        if (ragged_query != nullptr) {
            const DenseKeyValue& dense = std::get<DenseKeyValue>(operands.key_value);
            return RaggedExpression::scaledDotProductAttention(
                       *ragged_query, dense.k, dense.v, operands.value_head_dim, std::move(options), extra)
                .getValues();
        }
        return RaggedExpression::scaledDotProductAttention(
            std::get<Expression>(operands.query), ragged_key_value->k, ragged_key_value->v, std::move(options), extra);
    }

    const Expression& q = std::get<Expression>(operands.query);
    const DenseKeyValue& kv = std::get<DenseKeyValue>(operands.key_value);
    const std::optional<DataType> output_dtype = options.output_dtype;
    const Expression output = [&]() {
        const bool bias = operands.score_bias.has_value();
        if (operands.sequence_lengths.has_value()) {
            const auto& [q_lengths, kv_lengths] = operands.sequence_lengths.value();
            if (operands.dropout.has_value()) {
                const auto& [seed, offset] = operands.dropout.value();
                return bias ? Expression::scaledDotProductAttention(
                                  q, kv.k, kv.v, operands.score_bias.value(), q_lengths, kv_lengths, seed, offset, options)
                            : Expression::scaledDotProductAttention(q, kv.k, kv.v, q_lengths, kv_lengths, seed, offset, options);
            }
            return bias ? Expression::scaledDotProductAttention(
                              q, kv.k, kv.v, operands.score_bias.value(), q_lengths, kv_lengths, options)
                        : Expression::scaledDotProductAttention(q, kv.k, kv.v, q_lengths, kv_lengths, options);
        }
        if (operands.dropout.has_value()) {
            const auto& [seed, offset] = operands.dropout.value();
            return bias ? Expression::scaledDotProductAttentionWithDropout(
                              q, kv.k, kv.v, operands.score_bias.value(), seed, offset, options)
                        : Expression::scaledDotProductAttentionWithDropout(q, kv.k, kv.v, seed, offset, options);
        }
        return bias ? Expression::scaledDotProductAttention(q, kv.k, kv.v, operands.score_bias.value(), options)
                    : Expression::scaledDotProductAttention(q, kv.k, kv.v, options);
    }();
    return output_dtype.has_value() ? output.withOutputDType(output_dtype.value()) : output;
}

}  // namespace Thor::AttentionCore

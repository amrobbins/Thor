#pragma once

#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/RaggedExpression.h"

#include <cstdint>
#include <optional>
#include <utility>
#include <variant>

// The scaled dot-product attention the Attention and ScaledDotProductAttention layers run, built once for both: dense,
// with per-row sequence lengths, or ragged on either side (RaggedExpression::scaledDotProductAttention), each with an
// optional score bias and dropout.
namespace Thor::AttentionCore {

// a * b, or std::invalid_argument naming the layer and `what`.
uint64_t checkedMul(uint64_t a, uint64_t b, const char* layer, const char* what);

// How far one forward moves dropout's Philox offset: a draw for each score, B * H_q * S_q * S_kv. A ragged side's S is
// its per-row maximum.
uint64_t dropoutOffsetAdvance(
    uint64_t batch, uint64_t query_heads, uint64_t query_sequence, uint64_t key_value_sequence, const char* layer);

// A ragged attention operand: packed [T, heads, head_dim] values on the row partition `partition`, read through the
// offsets input `offsets`. k and v must be given the same `offsets` expression.
ThorImplementation::RaggedExpression raggedOperand(const ThorImplementation::Expression& values,
                                                   const ThorImplementation::Expression& offsets,
                                                   const ThorImplementation::RowPartitionDescriptor& partition,
                                                   ThorImplementation::DataType dtype,
                                                   uint64_t heads,
                                                   uint64_t head_dim);

struct DenseKeyValue {
    ThorImplementation::Expression k;
    ThorImplementation::Expression v;
};
struct RaggedKeyValue {
    ThorImplementation::RaggedExpression k;
    ThorImplementation::RaggedExpression v;
};

struct Operands {
    // Dense q is [B, S, H, D] in options' layout ([B, H, S, D] too when nothing is ragged); ragged q is packed. Both
    // must be set.
    std::variant<std::monostate, ThorImplementation::Expression, ThorImplementation::RaggedExpression> query;
    std::variant<std::monostate, DenseKeyValue, RaggedKeyValue> key_value;
    // v's head dim: needed for a ragged q against dense k and v.
    uint64_t value_head_dim = 0;
    std::optional<ThorImplementation::Expression> score_bias;
    // Per-row valid lengths of dense q and kv (INT32 [B]); not with a ragged side, whose partitions give them.
    std::optional<std::pair<ThorImplementation::Expression, ThorImplementation::Expression>> sequence_lengths;
    // Philox seed and offset, INT64 runtime scalars; options.dropout_probability is the rate.
    std::optional<std::pair<ThorImplementation::Expression, ThorImplementation::Expression>> dropout;
};

// The attention's output values: dense [B, S_q, H_q, D_v] (options' layout), or ragged q's packed [T_q, H_q, D_v].
// options: mask, scale, ALiBi, dropout rate, layouts and dtypes. A ragged side's maximum comes from its partition, so
// options leave the ragged maxima unset; the result has options.output_dtype.
ThorImplementation::Expression scaledDotProductAttention(const Operands& operands, ThorImplementation::AttentionOptions options);

}  // namespace Thor::AttentionCore

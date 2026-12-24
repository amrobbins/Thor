#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>

#include "DeepLearning/Api/Layers/Learning/CustomLayer.h"
#include "DeepLearning/Api/Layers/Learning/ScaledDotProductAttention.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Tensor/RaggedTensor.h"
#include "DeepLearning/Api/Tensor/Tensor.h"
#include "Utilities/TensorOperations/GpuAttention/CudnnAttention.h"

namespace nb = nanobind;
using namespace nb::literals;
using namespace Thor;

using DataType = ThorImplementation::DataType;
using AttentionMaskKind = ThorImplementation::AttentionMaskKind;
using AttentionTensorLayout = ThorImplementation::AttentionTensorLayout;

namespace {

AttentionTensorLayout parseAttentionTensorLayout(const std::string& value) {
    if (value == "bhsd")
        return AttentionTensorLayout::BHSD;
    if (value == "bshd")
        return AttentionTensorLayout::BSHD;
    throw nb::value_error("ScaledDotProductAttention tensor_layout must be one of: bhsd, bshd.");
}

std::string attentionTensorLayoutName(AttentionTensorLayout value) {
    switch (value) {
        case AttentionTensorLayout::BHSD:
            return "bhsd";
        case AttentionTensorLayout::BSHD:
            return "bshd";
        default:
            return "unknown";
    }
}

AttentionMaskKind parseAttentionMaskKind(const std::string& value) {
    if (value == "none")
        return AttentionMaskKind::None;
    if (value == "causal_top_left")
        return AttentionMaskKind::CausalTopLeft;
    if (value == "causal_bottom_right")
        return AttentionMaskKind::CausalBottomRight;
    if (value == "sliding_window_top_left")
        return AttentionMaskKind::SlidingWindowTopLeft;
    if (value == "sliding_window_bottom_right")
        return AttentionMaskKind::SlidingWindowBottomRight;
    throw nb::value_error(
        "ScaledDotProductAttention mask_kind must be one of: none, causal_top_left, causal_bottom_right, "
        "sliding_window_top_left, sliding_window_bottom_right.");
}

std::string attentionMaskKindName(AttentionMaskKind value) {
    switch (value) {
        case AttentionMaskKind::None:
            return "none";
        case AttentionMaskKind::CausalTopLeft:
            return "causal_top_left";
        case AttentionMaskKind::CausalBottomRight:
            return "causal_bottom_right";
        case AttentionMaskKind::SlidingWindowTopLeft:
            return "sliding_window_top_left";
        case AttentionMaskKind::SlidingWindowBottomRight:
            return "sliding_window_bottom_right";
    }
    return "unknown";
}

void requireNoMixedConvenienceAndExplicit(const std::optional<Tensor>& shared,
                                          const std::optional<Tensor>& q,
                                          const std::optional<Tensor>& kv,
                                          const char* what) {
    if (shared.has_value() && (q.has_value() || kv.has_value())) {
        std::string error = std::string("ScaledDotProductAttention instance: use either ") + what + " or explicit query/key_value " + what +
                            " inputs, not both.";
        throw nb::value_error(error.c_str());
    }
}

}  // namespace

void bind_scaled_dot_product_attention(nb::module_& layers) {
    auto sdpa = nb::class_<ScaledDotProductAttention, CustomLayer>(layers, "ScaledDotProductAttention");
    sdpa.attr("__module__") = "thor.layers";

    sdpa.def(
        "__init__",
        [](ScaledDotProductAttention* self,
           Network& network,
           nb::object query_input,
           nb::object key_input,
           nb::object value_input,
           std::optional<Tensor> bias_input,
           std::optional<std::string> tensor_layout,
           std::string mask_kind,
           int64_t diagonal_left_bound,
           int64_t diagonal_right_bound,
           bool use_alibi_mask,
           std::optional<double> attention_scale,
           DataType compute_data_type,
           std::optional<DataType> output_data_type,
           std::optional<Tensor> sequence_lengths,
           std::optional<Tensor> query_sequence_lengths,
           std::optional<Tensor> key_value_sequence_lengths,
           float dropout_probability,
           std::optional<int64_t> dropout_seed,
           int64_t dropout_offset) {
            requireNoMixedConvenienceAndExplicit(sequence_lengths, query_sequence_lengths, key_value_sequence_lengths, "sequence_lengths");
            if (attention_scale.has_value() && (!std::isfinite(attention_scale.value()) || attention_scale.value() <= 0.0)) {
                throw nb::value_error("ScaledDotProductAttention instance: attention_scale must be finite and > 0.");
            }
            if (!std::isfinite(dropout_probability) || dropout_probability < 0.0f || dropout_probability >= 1.0f) {
                throw nb::value_error("ScaledDotProductAttention instance: dropout_probability must be finite and in [0, 1).");
            }
            if (dropout_probability > 0.0f && dropout_offset < 0) {
                throw nb::value_error("ScaledDotProductAttention instance: dropout_offset must be non-negative when dropout is enabled.");
            }

            ScaledDotProductAttention::Builder builder;
            builder.network(network);
            const bool queryIsRagged = nb::isinstance<RaggedTensor>(query_input);
            const bool queryIsDense = nb::isinstance<Tensor>(query_input);
            if (!queryIsRagged && !queryIsDense)
                throw nb::type_error("ScaledDotProductAttention query_input must be thor.Tensor or thor.RaggedTensor.");

            const bool hasKey = !key_input.is_none();
            const bool hasValue = !value_input.is_none();
            if (hasKey != hasValue)
                throw nb::value_error("ScaledDotProductAttention key_input and value_input must be provided together.");

            if (!hasKey) {
                if (queryIsRagged) {
                    builder.selfInput(nb::cast<RaggedTensor>(query_input));
                } else {
                    builder.selfInput(nb::cast<Tensor>(query_input));
                }
            } else {
                const bool keyIsRagged = nb::isinstance<RaggedTensor>(key_input);
                const bool keyIsDense = nb::isinstance<Tensor>(key_input);
                const bool valueIsRagged = nb::isinstance<RaggedTensor>(value_input);
                const bool valueIsDense = nb::isinstance<Tensor>(value_input);
                if ((!keyIsRagged && !keyIsDense) || (!valueIsRagged && !valueIsDense)) {
                    throw nb::type_error("ScaledDotProductAttention key_input/value_input must be thor.Tensor or thor.RaggedTensor.");
                }
                if (keyIsRagged != valueIsRagged) {
                    throw nb::type_error("ScaledDotProductAttention key_input and value_input must both be dense or both be ragged.");
                }

                if (queryIsRagged) {
                    builder.queryInput(nb::cast<RaggedTensor>(query_input));
                } else {
                    builder.queryInput(nb::cast<Tensor>(query_input));
                }
                if (keyIsRagged) {
                    builder.keyInput(nb::cast<RaggedTensor>(key_input)).valueInput(nb::cast<RaggedTensor>(value_input));
                } else {
                    builder.keyInput(nb::cast<Tensor>(key_input)).valueInput(nb::cast<Tensor>(value_input));
                }
            }
            if (bias_input.has_value()) {
                builder.biasInput(bias_input.value());
            }
            if (tensor_layout.has_value())
                builder.tensorLayout(parseAttentionTensorLayout(tensor_layout.value()));
            builder.maskKind(parseAttentionMaskKind(mask_kind));
            if (diagonal_left_bound != 0) {
                builder.diagonalLeftBound(diagonal_left_bound);
            }
            if (diagonal_right_bound != 0) {
                builder.diagonalRightBound(diagonal_right_bound);
            }
            if (use_alibi_mask) {
                builder.useAlibiMask(true);
            }
            if (attention_scale.has_value()) {
                builder.attentionScale(attention_scale.value());
            }
            if (dropout_probability != 0.0f) {
                builder.dropoutProbability(dropout_probability).dropoutOffset(dropout_offset);
                if (dropout_seed.has_value()) {
                    builder.dropoutSeed(dropout_seed.value());
                }
            }
            builder.computeDataType(compute_data_type);
            if (output_data_type.has_value()) {
                builder.outputDataType(output_data_type.value());
            }
            if (sequence_lengths.has_value()) {
                builder.sequenceLengthsInput(sequence_lengths.value());
            } else {
                if (query_sequence_lengths.has_value()) {
                    builder.querySequenceLengthsInput(query_sequence_lengths.value());
                }
                if (key_value_sequence_lengths.has_value()) {
                    builder.keyValueSequenceLengthsInput(key_value_sequence_lengths.value());
                }
            }
            new (self) ScaledDotProductAttention(std::move(builder.build()));
        },
        "network"_a,
        "query_input"_a,
        "key_input"_a = nb::none(),
        "value_input"_a = nb::none(),
        "bias_input"_a.none() = nb::none(),
        "tensor_layout"_a.none() = nb::none(),
        "mask_kind"_a = "none",
        "diagonal_left_bound"_a = 0,
        "diagonal_right_bound"_a = 0,
        "use_alibi_mask"_a = false,
        "attention_scale"_a.none() = nb::none(),
        "compute_data_type"_a = DataType::FP32,
        "output_data_type"_a.none() = nb::none(),
        "sequence_lengths"_a.none() = nb::none(),
        "query_sequence_lengths"_a.none() = nb::none(),
        "key_value_sequence_lengths"_a.none() = nb::none(),
        "dropout_probability"_a = 0.0f,
        "dropout_seed"_a.none() = nb::none(),
        "dropout_offset"_a = int64_t{0});

    sdpa.def(
        "get_feature_output",
        [](ScaledDotProductAttention& self) -> nb::object {
            if (self.getRaggedFeatureOutput().has_value())
                return nb::cast(self.getRaggedFeatureOutput().value());
            return nb::cast(self.getOutput("output"));
        },
        R"nbdoc(Return the logical Tensor or RaggedTensor produced by this layer.)nbdoc");
    sdpa.def("get_tensor_layout", [](ScaledDotProductAttention& self) { return attentionTensorLayoutName(self.getTensorLayout()); });
    sdpa.def("get_mask_kind", [](ScaledDotProductAttention& self) { return attentionMaskKindName(self.getMaskKind()); });
    sdpa.def("get_diagonal_left_bound", &ScaledDotProductAttention::getDiagonalLeftBound);
    sdpa.def("get_diagonal_right_bound", &ScaledDotProductAttention::getDiagonalRightBound);
    sdpa.def("get_use_alibi_mask", &ScaledDotProductAttention::getUseAlibiMask);
    sdpa.def("get_attention_scale", &ScaledDotProductAttention::getAttentionScale);
    sdpa.def("get_dropout_probability", &ScaledDotProductAttention::getDropoutProbability);
    sdpa.def("get_dropout_seed", &ScaledDotProductAttention::getDropoutSeed);
    sdpa.def("get_dropout_offset", &ScaledDotProductAttention::getDropoutOffset);
    sdpa.def("get_use_sequence_lengths", &ScaledDotProductAttention::getUseSequenceLengths);
    sdpa.def("get_use_ragged_input", &ScaledDotProductAttention::getUseRaggedInput);
    sdpa.def("get_query_is_ragged", &ScaledDotProductAttention::getQueryIsRagged);
    sdpa.def("get_key_value_is_ragged", &ScaledDotProductAttention::getKeyValueIsRagged);
    sdpa.def("get_use_bias", &ScaledDotProductAttention::getUseBias);
    sdpa.def("get_bias_input", &ScaledDotProductAttention::getBiasInput);
    sdpa.def("get_query_sequence_lengths_input", &ScaledDotProductAttention::getQuerySequenceLengthsInput);
    sdpa.def("get_key_value_sequence_lengths_input", &ScaledDotProductAttention::getKeyValueSequenceLengthsInput);
    sdpa.def("get_query_ragged_input", &ScaledDotProductAttention::getQueryRaggedInput);
    sdpa.def("get_key_ragged_input", &ScaledDotProductAttention::getKeyRaggedInput);
    sdpa.def("get_value_ragged_input", &ScaledDotProductAttention::getValueRaggedInput);
    sdpa.def("get_compute_data_type", &ScaledDotProductAttention::getComputeDataType);
    sdpa.def("get_output_data_type", &ScaledDotProductAttention::getOutputDataType);

    sdpa.attr("__doc__") = R"nbdoc(
cuDNN-backed scaled dot-product attention layer for already-projected Q/K/V tensors.

Dense API tensor shapes omit batch.  ``tensor_layout='bhsd'`` means
``[heads, sequence, head_dim]`` and ``tensor_layout='bshd'`` means
``[sequence, heads, head_dim]``.  Canonical ragged inputs instead use
``thor.RaggedTensor`` logical values shaped ``[M, heads, head_dim]``
with a canonical ``[1]`` row-partition token. Physical packed capacity
``[B*M, heads, head_dim]`` is established only when the network is placed.
cuDNN-specific lengths and element offsets remain private backend metadata.

FP16/BF16 production support:

* Q/K/V/O must all use the same FP16 or BF16 dtype.  ``compute_data_type`` should
  be FP32 and ``output_data_type`` should normally match Q/K/V.
* Forward and backward are supported for self-attention, cross-attention, MHA,
  GQA, and MQA.  Query heads must be an integer multiple of key/value heads.
* Masks: ``none``, ``causal_top_left``, ``causal_bottom_right``,
  ``sliding_window_top_left``, and ``sliding_window_bottom_right``.
* ALiBi requires a causal/sliding diagonal mask and ``diagonal_right_bound == 0``.
  Positive right bounds with ALiBi are rejected because cuDNN rejects that graph.
* ``bias_input`` is score-space additive bias with API shape
  ``[1|Hq, 1|Sq, 1|Skv]`` and dtype equal to ``compute_data_type``.  Forward
  supports sequence broadcast.  A bias with ``Skv`` extent 1 is constant along
  each softmax row, so it is dropped (it changes nothing; its gradient is zero).
  Backward materializes a ``Sq``-broadcast bias to dense score space before cuDNN
  backward and reduces dBias back to the public bias shape.  Ragged + additive-bias backward is rejected.
* Dense/padded attention may use ``sequence_lengths`` or the explicit
  ``query_sequence_lengths``/``key_value_sequence_lengths`` pair.
* Query and key/value domains may be dense or ragged independently. Key and value
  must use the same domain; a ragged key/value pair must share one canonical row
  partition. When either domain is ragged, BSHD/token-major layout is required and
  Thor synthesizes a uniform private row partition for the dense side before calling
  cuDNN. The output is ragged exactly when the query is ragged. Supplying dense
  sequence-length metadata together with any RaggedTensor input is rejected.
* ``dropout_probability``/``dropout_seed``/``dropout_offset`` expose cuDNN Philox
  attention dropout.  Thor advances the runtime dropout offset by
  ``B * Hq * Sq * Skv``.  ``dropout_seed=None`` (the default) takes each stamp's seed
  from the network's seed (``Network.seed``), so a seeded network repeats its masks.

Q, K, V and the output are FP16 or BF16. There is no FP8 attention core: cuDNN's scales tensor-wide, and Thor's
scaled FP8 is block-scaled only (an attention layer's projections run in FP8 with ``Attention``'s
``fp8_block_scaling``).

Important combination rules:

* Bottom-right/decode masks currently require additive bias, ALiBi, and dropout
  to be disabled in the production cuDNN primary SDPA path.
* Paged KV cache is not exposed by this layer.  It is available only through the
  low-level physical expression API as an inference-only FP16/BF16 path with
  padding-mask sequence lengths, no bias, and no dropout.
* Experimental cuDNN support-surface probe environment variables can bypass some
  guards for measurement, but those combinations are not user-facing support
  guarantees.
)nbdoc";
}

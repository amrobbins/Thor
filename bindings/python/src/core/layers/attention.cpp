#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cmath>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "DeepLearning/Api/Initializers/Initializer.h"
#include "DeepLearning/Api/Layers/Learning/Attention.h"
#include "DeepLearning/Api/Layers/Learning/CustomLayer.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Optimizers/Optimizer.h"
#include "DeepLearning/Api/Tensor/RaggedTensor.h"
#include "DeepLearning/Api/Tensor/Tensor.h"
#include "Utilities/Expression/DynamicExpression.h"
#include "bindings/python/src/core/cast.h"

namespace nb = nanobind;
using namespace nb::literals;
using namespace Thor;

using DataType = ThorImplementation::DataType;
using AttentionMaskKind = ThorImplementation::AttentionMaskKind;
using RotaryScalingKind = ThorImplementation::RotaryScalingKind;
namespace pybind = Thor::PythonBindings;

namespace {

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
        "Attention mask_kind must be one of: none, causal_top_left, causal_bottom_right, "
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

RotaryScalingKind parseRotaryScalingKind(const std::string& value) {
    if (value == "none")
        return RotaryScalingKind::None;
    if (value == "linear")
        return RotaryScalingKind::Linear;
    if (value == "dynamic_ntk" || value == "dynamic")
        return RotaryScalingKind::DynamicNTK;
    if (value == "yarn")
        return RotaryScalingKind::Yarn;
    if (value == "longrope" || value == "long_rope")
        return RotaryScalingKind::LongRope;
    if (value == "llama3")
        return RotaryScalingKind::Llama3;
    throw nb::value_error("Attention rope_scaling_kind must be one of: none, linear, dynamic_ntk, yarn, longrope, llama3.");
}

std::string rotaryScalingKindName(RotaryScalingKind value) {
    switch (value) {
        case RotaryScalingKind::None:
            return "none";
        case RotaryScalingKind::Linear:
            return "linear";
        case RotaryScalingKind::DynamicNTK:
            return "dynamic_ntk";
        case RotaryScalingKind::Yarn:
            return "yarn";
        case RotaryScalingKind::LongRope:
            return "longrope";
        case RotaryScalingKind::Llama3:
            return "llama3";
    }
    return "unknown";
}

std::optional<DataType> optionalDataTypeFromPython(const nb::object& obj,
                                                   const char* functionName,
                                                   const char* argumentName) {
    if (obj.is_none()) {
        return std::nullopt;
    }
    return pybind::castArgument<DataType>(obj, functionName, argumentName, "thor.DataType or None", false);
}

// fp8_block_scaling: None or False, no FP8 GEMMs; True, all three of each projection; or a thor.physical.Fp8MatmulRecipe.
// A recipe naming no GEMM is the same as None. (FullyConnected's argument, the same way.)
std::optional<ThorImplementation::Expression::Fp8MatmulRecipe> fp8RecipeFromPython(const nb::object& setting) {
    using Recipe = ThorImplementation::Expression::Fp8MatmulRecipe;
    if (setting.is_none()) {
        return std::nullopt;
    }
    if (nb::isinstance<nb::bool_>(setting)) {
        return nb::cast<bool>(setting) ? std::optional<Recipe>(Recipe{}) : std::nullopt;
    }
    if (nb::isinstance<Recipe>(setting)) {
        const Recipe recipe = nb::cast<Recipe>(setting);
        if (!recipe.forward && !recipe.lhs_gradient && !recipe.rhs_gradient) {
            return std::nullopt;
        }
        return recipe;
    }
    throw nb::type_error("Attention fp8_block_scaling must be a bool, a thor.physical.Fp8MatmulRecipe, or None.");
}

ThorImplementation::Expression makePythonEpilogueInput(const nb::object& outputDTypeObj, const nb::object& computeDTypeObj) {
    std::optional<DataType> outputDType = optionalDataTypeFromPython(outputDTypeObj, "Attention.epilogue_input", "output_dtype");
    std::optional<DataType> computeDType = optionalDataTypeFromPython(computeDTypeObj, "Attention.epilogue_input", "compute_dtype");
    return Attention::epilogueInput(computeDType, outputDType);
}

ThorImplementation::Expression makePythonEpilogueAuxInput(const std::string& inputName,
                                                          const nb::object& outputDTypeObj,
                                                          const nb::object& computeDTypeObj) {
    std::optional<DataType> outputDType = optionalDataTypeFromPython(outputDTypeObj, "Attention.epilogue_aux_input", "output_dtype");
    std::optional<DataType> computeDType = optionalDataTypeFromPython(computeDTypeObj, "Attention.epilogue_aux_input", "compute_dtype");
    return Attention::epilogueAuxInput(inputName, computeDType, outputDType);
}

void applyPythonEpilogueInputs(Attention::Builder& builder, const nb::object& epilogueInputs) {
    if (epilogueInputs.is_none()) {
        return;
    }
    nb::dict inputsDict = pybind::castOrTypeError<nb::dict>(
        epilogueInputs, "Attention() argument 'epilogue_inputs'", "dict[str, thor.Tensor] or None", false);
    size_t index = 0;
    for (auto item : inputsDict) {
        const std::string keyContext = "Attention() argument 'epilogue_inputs' key[" + std::to_string(index) + "]";
        std::string name = pybind::castOrTypeError<std::string>(item.first, keyContext, "str", false);
        const std::string valueContext = "Attention() argument 'epilogue_inputs'[" + name + "]";
        Tensor tensor = pybind::castOrTypeError<Tensor>(item.second, valueContext, "thor.Tensor", false);
        builder.epilogueInput(name, tensor);
        ++index;
    }
}

void applyPythonEpilogue(Attention::Builder& builder, const nb::object& epilogue) {
    if (epilogue.is_none()) {
        return;
    }
    builder.epilogue(pybind::castArgument<ThorImplementation::Expression>(
        epilogue, "Attention", "epilogue", "thor.physical.Expression or None", false));
}

}  // namespace

void bind_attention(nb::module_& layers) {
    auto attention = nb::class_<Attention, CustomLayer>(layers, "Attention");
    attention.attr("__module__") = "thor.layers";

    attention.def(
        "__init__",
        [](Attention* self,
           Network& network,
           nb::object query_input,
           nb::object key_input,
           nb::object value_input,
           uint32_t num_heads,
           std::optional<uint32_t> num_key_value_heads,
           std::optional<uint32_t> head_dim,
           std::optional<uint32_t> value_dim,
           std::optional<uint32_t> output_features,
           bool has_bias,
           std::string mask_kind,
           int64_t diagonal_left_bound,
           int64_t diagonal_right_bound,
           bool use_alibi_mask,
           std::optional<double> attention_scale,
           bool use_rope,
           uint64_t rope_rotary_dim,
           double rope_base,
           int64_t rope_position_offset,
           bool rope_interleaved,
           std::string rope_scaling_kind,
           double rope_scaling_factor,
           uint64_t rope_original_max_position_embeddings,
           std::optional<double> rope_attention_factor,
           double rope_yarn_beta_fast,
           double rope_yarn_beta_slow,
           double rope_llama3_low_freq_factor,
           double rope_llama3_high_freq_factor,
           std::vector<double> rope_long_rope_short_factors,
           std::vector<double> rope_long_rope_long_factors,
           std::optional<DataType> weights_data_type,
           DataType compute_data_type,
           std::optional<DataType> output_data_type,
           std::shared_ptr<Initializer> weights_initializer,
           std::shared_ptr<Initializer> bias_initializer,
           std::shared_ptr<Optimizer> optimizer,
           bool rope_in_place,
           float sdpa_dropout_probability,
           std::optional<int64_t> sdpa_dropout_seed,
           int64_t sdpa_dropout_offset,
           std::optional<Tensor> query_sequence_lengths,
           std::optional<Tensor> key_value_sequence_lengths,
           std::optional<Tensor> score_bias_input,
           nb::object epilogue,
           nb::object epilogue_inputs,
           std::optional<int64_t> rope_query_position_offset,
           std::optional<int64_t> rope_key_position_offset,
           std::optional<Tensor> rope_query_position_offsets,
           std::optional<Tensor> rope_key_position_offsets,
           float output_dropout_probability,
           std::optional<int64_t> output_dropout_seed,
           nb::object residual_input,
           nb::object fp8_block_scaling) {
            if (num_heads == 0) {
                throw nb::value_error("Attention instance: num_heads must be > 0.");
            }
            const std::optional<ThorImplementation::Expression::Fp8MatmulRecipe> fp8Recipe = fp8RecipeFromPython(fp8_block_scaling);
            if (num_key_value_heads.has_value() && num_key_value_heads.value() == 0) {
                throw nb::value_error("Attention instance: num_key_value_heads must be > 0.");
            }
            if (head_dim.has_value() && head_dim.value() == 0) {
                throw nb::value_error("Attention instance: head_dim must be > 0.");
            }
            if (value_dim.has_value() && value_dim.value() == 0) {
                throw nb::value_error("Attention instance: value_dim must be > 0.");
            }
            if (output_features.has_value() && output_features.value() == 0) {
                throw nb::value_error("Attention instance: output_features must be > 0.");
            }
            if (!std::isfinite(sdpa_dropout_probability) || sdpa_dropout_probability < 0.0f ||
                sdpa_dropout_probability >= 1.0f) {
                throw nb::value_error("Attention instance: sdpa_dropout_probability must be finite and in [0, 1).");
            }
            if (!std::isfinite(output_dropout_probability) || output_dropout_probability < 0.0f ||
                output_dropout_probability >= 1.0f) {
                throw nb::value_error("Attention instance: output_dropout_probability must be finite and in [0, 1).");
            }
            if (query_sequence_lengths.has_value() != key_value_sequence_lengths.has_value()) {
                throw nb::value_error(
                    "Attention instance: query_sequence_lengths and key_value_sequence_lengths must be provided together.");
            }
            if (!use_rope && (rope_query_position_offset.has_value() || rope_key_position_offset.has_value() ||
                              rope_query_position_offsets.has_value() || rope_key_position_offsets.has_value())) {
                throw nb::value_error(
                    "Attention instance: RoPE position offsets require use_rope=True.");
            }
            Attention::Builder builder;
            builder.network(network);
            if (nb::isinstance<RaggedTensor>(query_input)) {
                builder.queryInput(nb::cast<RaggedTensor>(query_input));
            } else if (nb::isinstance<Tensor>(query_input)) {
                builder.queryInput(nb::cast<Tensor>(query_input));
            } else {
                throw nb::type_error("Attention query_input must be thor.Tensor or thor.RaggedTensor.");
            }
            if (nb::isinstance<RaggedTensor>(key_input)) {
                builder.keyInput(nb::cast<RaggedTensor>(key_input));
            } else if (nb::isinstance<Tensor>(key_input)) {
                builder.keyInput(nb::cast<Tensor>(key_input));
            } else {
                throw nb::type_error("Attention key_input must be thor.Tensor or thor.RaggedTensor.");
            }
            if (nb::isinstance<RaggedTensor>(value_input)) {
                builder.valueInput(nb::cast<RaggedTensor>(value_input));
            } else if (nb::isinstance<Tensor>(value_input)) {
                builder.valueInput(nb::cast<Tensor>(value_input));
            } else {
                throw nb::type_error("Attention value_input must be thor.Tensor or thor.RaggedTensor.");
            }
            builder.numHeads(num_heads).hasBias(has_bias).maskKind(parseAttentionMaskKind(mask_kind));
            if (score_bias_input.has_value()) {
                builder.scoreBiasInput(score_bias_input.value());
            }
            if (!residual_input.is_none()) {
                if (nb::isinstance<RaggedTensor>(residual_input)) {
                    builder.residualInput(nb::cast<RaggedTensor>(residual_input));
                } else if (nb::isinstance<Tensor>(residual_input)) {
                    builder.residualInput(nb::cast<Tensor>(residual_input));
                } else {
                    throw nb::type_error("Attention residual_input must be thor.Tensor, thor.RaggedTensor, or None.");
                }
            }
            applyPythonEpilogueInputs(builder, epilogue_inputs);
            applyPythonEpilogue(builder, epilogue);

            if (query_sequence_lengths.has_value()) {
                builder.querySequenceLengthsInput(query_sequence_lengths.value());
                builder.keyValueSequenceLengthsInput(key_value_sequence_lengths.value());
            }
            if (num_key_value_heads.has_value()) {
                builder.numKeyValueHeads(num_key_value_heads.value());
            }
            if (head_dim.has_value()) {
                builder.headDim(head_dim.value());
            }
            if (value_dim.has_value()) {
                builder.valueDim(value_dim.value());
            }
            if (output_features.has_value()) {
                builder.outputFeatures(output_features.value());
            }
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
            if (sdpa_dropout_probability != 0.0f) {
                builder.sdpaDropoutProbability(sdpa_dropout_probability).sdpaDropoutOffset(sdpa_dropout_offset);
                if (sdpa_dropout_seed.has_value()) {
                    builder.sdpaDropoutSeed(sdpa_dropout_seed.value());
                }
            }
            if (output_dropout_probability != 0.0f) {
                builder.outputDropoutProbability(output_dropout_probability);
                if (output_dropout_seed.has_value()) {
                    builder.outputDropoutSeed(output_dropout_seed.value());
                }
            }
            if (use_rope) {
                ThorImplementation::RotaryPositionEmbeddingOptions rope_options;
                rope_options.rotary_dim = rope_rotary_dim;
                rope_options.base = rope_base;
                rope_options.position_offset = rope_position_offset;
                rope_options.interleaved = rope_interleaved;
                rope_options.scaling_kind = parseRotaryScalingKind(rope_scaling_kind);
                rope_options.scaling_factor = rope_scaling_factor;
                rope_options.original_max_position_embeddings = rope_original_max_position_embeddings;
                rope_options.attention_factor = rope_attention_factor;
                rope_options.yarn_beta_fast = rope_yarn_beta_fast;
                rope_options.yarn_beta_slow = rope_yarn_beta_slow;
                rope_options.llama3_low_freq_factor = rope_llama3_low_freq_factor;
                rope_options.llama3_high_freq_factor = rope_llama3_high_freq_factor;
                rope_options.long_rope_short_factors = std::move(rope_long_rope_short_factors);
                rope_options.long_rope_long_factors = std::move(rope_long_rope_long_factors);
                builder.ropeOptions(std::move(rope_options));
                if (rope_query_position_offset.has_value()) {
                    builder.queryRopePositionOffset(rope_query_position_offset.value());
                }
                if (rope_key_position_offset.has_value()) {
                    builder.keyRopePositionOffset(rope_key_position_offset.value());
                }
                if (rope_query_position_offsets.has_value()) {
                    builder.queryRopePositionOffsetsInput(rope_query_position_offsets.value());
                }
                if (rope_key_position_offsets.has_value()) {
                    builder.keyRopePositionOffsetsInput(rope_key_position_offsets.value());
                }
            }
            if (rope_in_place) {
                builder.ropeInPlace(true);
            }
            if (weights_data_type.has_value()) {
                builder.weightsDataType(weights_data_type.value());
            }
            builder.computeDataType(compute_data_type);
            if (output_data_type.has_value()) {
                builder.outputDataType(output_data_type.value());
            }
            if (weights_initializer != nullptr) {
                builder.weightsInitializer(std::move(weights_initializer));
            }
            if (bias_initializer != nullptr) {
                builder.biasInitializer(std::move(bias_initializer));
            }
            if (optimizer != nullptr) {
                builder.optimizer(std::move(optimizer));
            }
            if (fp8Recipe.has_value()) {
                builder.fp8BlockScaling(fp8Recipe.value());
            }

            new (self) Attention(std::move(builder.build()));
        },
        "network"_a,
        "query_input"_a,
        "key_input"_a,
        "value_input"_a,
        "num_heads"_a,
        "num_key_value_heads"_a.none() = nb::none(),
        "head_dim"_a.none() = nb::none(),
        "value_dim"_a.none() = nb::none(),
        "output_features"_a.none() = nb::none(),
        "has_bias"_a = false,
        "mask_kind"_a = "none",
        "diagonal_left_bound"_a = 0,
        "diagonal_right_bound"_a = 0,
        "use_alibi_mask"_a = false,
        "attention_scale"_a.none() = nb::none(),
        "use_rope"_a = false,
        "rope_rotary_dim"_a = 0,
        "rope_base"_a = 10000.0,
        "rope_position_offset"_a = 0,
        "rope_interleaved"_a = false,
        "rope_scaling_kind"_a = "none",
        "rope_scaling_factor"_a = 1.0,
        "rope_original_max_position_embeddings"_a = 0,
        "rope_attention_factor"_a.none() = nb::none(),
        "rope_yarn_beta_fast"_a = 32.0,
        "rope_yarn_beta_slow"_a = 1.0,
        "rope_llama3_low_freq_factor"_a = 1.0,
        "rope_llama3_high_freq_factor"_a = 4.0,
        "rope_long_rope_short_factors"_a = std::vector<double>{},
        "rope_long_rope_long_factors"_a = std::vector<double>{},
        "weights_data_type"_a.none() = nb::none(),
        "compute_data_type"_a = DataType::FP32,
        "output_data_type"_a.none() = nb::none(),
        "weights_initializer"_a.none() = nb::none(),
        "bias_initializer"_a.none() = nb::none(),
        "optimizer"_a.none() = nb::none(),
        "rope_in_place"_a = false,
        "sdpa_dropout_probability"_a = 0.0f,
        "sdpa_dropout_seed"_a.none() = nb::none(),
        "sdpa_dropout_offset"_a = int64_t{0},
        "query_sequence_lengths"_a.none() = nb::none(),
        "key_value_sequence_lengths"_a.none() = nb::none(),
        "score_bias_input"_a.none() = nb::none(),
        "epilogue"_a.none() = nb::none(),
        "epilogue_inputs"_a.none() = nb::none(),
        "rope_query_position_offset"_a.none() = nb::none(),
        "rope_key_position_offset"_a.none() = nb::none(),
        "rope_query_position_offsets"_a.none() = nb::none(),
        "rope_key_position_offsets"_a.none() = nb::none(),
        "output_dropout_probability"_a = 0.0f,
        "output_dropout_seed"_a.none() = nb::none(),
        "residual_input"_a = nb::none(),
        "fp8_block_scaling"_a.none() = nb::none(),
        R"nbdoc(
Public transformer attention layer built from learned Q/K/V/O projections and the
cuDNN scaled-dot-product attention stage.

API tensor shapes omit batch. ``query_input`` is ``[Sq, query_features]``;
``key_input`` and ``value_input`` are independently supplied as ``[Skv, key_features]``
and ``[Skv, value_features]``. K and V must share sequence geometry, but their feature
widths and source tensors are independent. Placement adds the batch dimension, so the cuDNN hot path consumes semantic
``[B, H, S, D]`` tensors after projection.

Supported production dtype surface:

* FP16 and BF16 forward/backward are the first-class training path.  Q/K/V/O use
  one FP16 or BF16 storage dtype and attention compute/intermediate dtype is FP32.
* ``fp8_block_scaling`` (bool, ``thor.physical.Fp8MatmulRecipe``, or None; default
  None) runs the four projections' GEMMs in block-scaled FP8: E4M3 by blocks of 32,
  each with its own power-of-2 scale (compute capability 10 or later).  ``True`` runs
  all three GEMMs of each projection: the forward Y = X W, the input gradient
  dX = dY W^T (the recipe's ``lhs_gradient``) and the weight gradient dW = X^T dY
  (``rhs_gradient``).  ``thor.physical.Fp8MatmulRecipe(lhs_gradient=False,
  rhs_gradient=False)`` gives an FP8 forward with a backward in the weights' dtype.
  Each FP8 GEMM computes in FP32 and writes the layer's FP16/BF16 dtype; a weight
  gradient is FP32.  The input feature counts, the projection widths (heads x head
  or value dim) and ``output_features`` must be multiples of 16; ragged inputs are
  not supported.  Each weight matrix is quantized once, and again only after it
  changes: once a training step, never again for frozen weights or in inference.
  Where the forward and the input gradient run FP8, the weights default to BF16
  and may be FP32, FP16 or BF16 (``weights_data_type``); the biases are in the
  layer's dtype.
* The scaled dot-product attention between the projections is not FP8 in this
  layer: it runs in the FP16/BF16 dtype (cuDNN's FP8 attention has no backward).
  Use ``thor.layers.ScaledDotProductAttention`` for the experimental FP8
  forward-only low-level SDPA path.

Supported features for FP16/BF16:

* Q, K, and V are independent inputs. Self-attention is expressed by passing the same
  tensor for all three; conventional cross-attention passes the decoder state as Q and
  the encoder state as both K and V.
* MHA, GQA, and MQA: ``num_heads`` must be an integer multiple of
  ``num_key_value_heads``.
* RoPE with ``none``, ``linear``, ``dynamic_ntk``, ``yarn``, ``longrope``, and
  ``llama3`` scaling parameterizations.
  ``rope_position_offset`` is the shared Q/K origin. Cross-attention may override it
  independently with ``rope_query_position_offset`` and ``rope_key_position_offset``.
  Ragged attention may instead provide per-row absolute origins through the INT32
  logical-[1] ``rope_query_position_offsets`` and ``rope_key_position_offsets`` inputs;
  a supplied per-row input replaces the scalar origin for that side. Q and K still
  share the same rotary basis/scaling parameters. Dynamic-NTK and LongRoPE use
  FP32 positional metadata, so absolute positions/extents and
  ``rope_original_max_position_embeddings`` must remain at most 16,777,216 for exact
  integer representation. Thor validates this statically for scalar origins; values
  supplied through per-row origin tensors must obey the same bound at runtime.
* Masks: ``none``, ``causal_top_left``, ``causal_bottom_right``,
  ``sliding_window_top_left``, and ``sliding_window_bottom_right``.
* ALiBi only with causal/sliding diagonal masks and ``diagonal_right_bound == 0``;
  cuDNN rejects ALiBi with a positive right bound.
* Additive score bias via ``score_bias_input`` with logical API shape
  ``[1|num_heads, 1|Sq, 1|Skv]`` and dtype equal to ``compute_data_type``.  Forward
  supports sequence broadcast.  A bias with ``Skv`` extent 1 is constant along
  each softmax row, so it is dropped (it changes nothing; its gradient is zero).
  Backward materializes a ``Sq``-broadcast bias to dense score space before cuDNN
  backward, then reduces dBias back to the public bias shape.  Ragged + additive-bias backward is rejected.
* Output-projection epilogues support the primary projected output plus named
  auxiliary tensors. Auxiliary tensors must already match the public Attention
  output shape, storage dtype, and placement; Thor does not insert conversions.
* ``sdpa_dropout_probability``, ``sdpa_dropout_seed``, and ``sdpa_dropout_offset``
  control cuDNN Philox dropout on the SDPA probability matrix. Thor advances the
  runtime offset by ``B * Hq * Sq * Skv``.
* A dropout seed left as None (the default) is taken, for each stamp, from the
  network's seed (``Network.seed``): a seeded network repeats its masks, an unseeded
  one draws fresh ones. Layers and their two dropouts get independent seeds. A
  given seed is kept and saved; an unset one is saved as null.
* ``output_dropout_probability`` controls dropout after the learned output projection.
  When ``residual_input`` is supplied, the exact contract is
  ``residual_input + dropout(projected_output)`` during training. Thor fuses residual
  addition into the projection GEMM when output dropout is inactive (including
  validation/inference), and otherwise uses one native fused dropout+residual post-op.
  A residual must match the query/output domain; ragged residuals must share the exact
  query row partition.
* Padding masks use ``query_sequence_lengths`` and ``key_value_sequence_lengths``
  together, both int32 logical ``[1]`` tensors.
* ``query_input``, ``key_input``, and ``value_input`` accept ``thor.Tensor`` or
  ``thor.RaggedTensor``. K and V must both be dense or both ragged and must share the same
  sequence geometry; their feature widths and source tensors may differ. The output domain
  follows Q: dense Q produces dense O, while ragged Q preserves the query row partition on O.
  All four dense/ragged Q/O and K/V combinations are supported. RoPE positions reset at each packed row;
  scalar origins apply to a dense side or every row of a ragged side, while the optional
  per-row origin tensors replace the scalar origin for the corresponding ragged domain.
  Q and K need only have the same logical batch size.

Important combination rules:

* Bottom-right/decode masks currently require additive bias, ALiBi, and dropout
  to be disabled in the production cuDNN primary SDPA path.
* This layer does not expose paged KV cache; use the physical expression SDPA API
  for the low-level inference-only paged-KV path.
)nbdoc");

    attention.def_static(
        "epilogue_input",
        &makePythonEpilogueInput,
        "output_dtype"_a.none() = nb::none(),
        "compute_dtype"_a.none() = nb::none(),
        R"nbdoc(Return the primary output-projection input expression expected by an Attention epilogue.)nbdoc");

    attention.def_static(
        "epilogue_aux_input",
        &makePythonEpilogueAuxInput,
        "name"_a,
        "output_dtype"_a.none() = nb::none(),
        "compute_dtype"_a.none() = nb::none(),
        R"nbdoc(Return a named auxiliary tensor input expression for an Attention epilogue.)nbdoc");

    attention.def("get_feature_output", [](Attention& self) -> nb::object {
        if (self.getRaggedFeatureOutput().has_value()) {
            return nb::cast(self.getRaggedFeatureOutput().value());
        }
        return nb::cast(self.getOutput("feature_output"));
    });
    attention.def("get_num_heads", &Attention::getNumHeads);
    attention.def("get_num_key_value_heads", &Attention::getNumKeyValueHeads);
    attention.def("get_head_dim", &Attention::getHeadDim);
    attention.def("get_value_dim", &Attention::getValueDim);
    attention.def("get_output_features", &Attention::getOutputFeatures);
    attention.def("get_has_bias", &Attention::getHasBias);
    attention.def("get_use_rope", &Attention::getUseRope);
    attention.def("get_rope_in_place", &Attention::getRopeInPlace);
    attention.def("get_rope_query_position_offset", &Attention::getQueryRopePositionOffset);
    attention.def("get_rope_key_position_offset", &Attention::getKeyRopePositionOffset);
    attention.def("get_rope_query_position_offsets_input", [](Attention& self) { return self.getQueryRopePositionOffsetsInput(); });
    attention.def("get_rope_key_position_offsets_input", [](Attention& self) { return self.getKeyRopePositionOffsetsInput(); });
    attention.def("get_rope_scaling_kind", [](Attention& self) { return rotaryScalingKindName(self.getRopeOptions().scaling_kind); });
    attention.def("get_rope_scaling_factor", [](Attention& self) { return self.getRopeOptions().scaling_factor; });
    attention.def("get_rope_original_max_position_embeddings",
                  [](Attention& self) { return self.getRopeOptions().original_max_position_embeddings; });
    attention.def("get_mask_kind", [](Attention& self) { return attentionMaskKindName(self.getMaskKind()); });
    attention.def("get_diagonal_left_bound", &Attention::getDiagonalLeftBound);
    attention.def("get_diagonal_right_bound", &Attention::getDiagonalRightBound);
    attention.def("get_use_alibi_mask", &Attention::getUseAlibiMask);
    attention.def("get_attention_scale", &Attention::getAttentionScale);
    attention.def("get_sdpa_dropout_probability", &Attention::getSdpaDropoutProbability);
    attention.def("set_training_dropout_enabled",
                  [](Attention& layer, bool enabled) { layer.setTrainingDropoutEnabled(enabled); },
                  "enabled"_a);
    attention.def("is_training_dropout_enabled",
                  [](const Attention& layer) { return layer.isTrainingDropoutEnabled(); });
    attention.def("get_sdpa_dropout_seed", &Attention::getSdpaDropoutSeed);
    attention.def("get_sdpa_dropout_offset", &Attention::getSdpaDropoutOffset);
    attention.def("get_output_dropout_probability", &Attention::getOutputDropoutProbability);
    attention.def("get_output_dropout_seed", &Attention::getOutputDropoutSeed);
    attention.def("get_use_residual", &Attention::getUseResidual);
    attention.def("get_residual_input", [](Attention& self) -> nb::object {
        if (self.getRaggedResidualInput().has_value()) {
            return nb::cast(self.getRaggedResidualInput().value());
        }
        const std::optional<Tensor> residual = self.getResidualInput();
        return residual.has_value() ? nb::cast(residual.value()) : nb::none();
    });
    attention.def("get_use_ragged", &Attention::getUseRagged);
    attention.def("get_query_ragged", &Attention::getQueryRagged);
    attention.def("get_key_value_ragged", &Attention::getKeyValueRagged);
    attention.def("get_query_input", [](Attention& self) -> nb::object {
        if (self.getRaggedQueryInput().has_value()) return nb::cast(self.getRaggedQueryInput().value());
        return nb::cast(self.getQueryInput());
    });
    attention.def("get_key_input", [](Attention& self) -> nb::object {
        if (self.getRaggedKeyInput().has_value()) return nb::cast(self.getRaggedKeyInput().value());
        return nb::cast(self.getKeyInput());
    });
    attention.def("get_value_input", [](Attention& self) -> nb::object {
        if (self.getRaggedValueInput().has_value()) return nb::cast(self.getRaggedValueInput().value());
        return nb::cast(self.getValueInput());
    });
    attention.def("get_use_score_bias", &Attention::getUseScoreBias);
    attention.def("get_score_bias_input", [](Attention& self) { return self.getScoreBiasInput(); });
    attention.def("get_use_sequence_lengths", &Attention::getUseSequenceLengths);
    attention.def("get_query_sequence_lengths_input", [](Attention& self) { return self.getQuerySequenceLengthsInput(); });
    attention.def("get_key_value_sequence_lengths_input", [](Attention& self) { return self.getKeyValueSequenceLengthsInput(); });
    attention.def("get_weights_data_type", &Attention::getWeightsDataType);
    attention.def("get_compute_data_type", &Attention::getComputeDataType);
    attention.def("get_output_data_type", &Attention::getOutputDataType);
    attention.def("get_fp8_block_scaling",
                  &Attention::getFp8BlockScaling,
                  R"nbdoc(
Return which GEMMs of the four projections run block-scaled FP8, as a
``thor.physical.Fp8MatmulRecipe``, or None when none do.
)nbdoc");
    attention.def("get_has_epilogue", &Attention::hasEpilogue);
    attention.def("get_epilogue_input_names", [](Attention& self) {
        std::vector<std::string> names;
        names.reserve(self.getEpilogueInputBindings().size());
        for (const auto& [name, tensor] : self.getEpilogueInputBindings()) {
            (void)tensor;
            names.push_back(name);
        }
        return names;
    });
    attention.def("_debug_expression", [](Attention& self) { return self.getExpression(); });
}

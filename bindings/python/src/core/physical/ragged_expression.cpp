// thor.physical.RaggedExpression: packed values on a row partition, with the ragged ops of
// ThorImplementation::RaggedExpression. A ragged CustomLayer's build(context) gets its ragged inputs as these
// (context.ragged(name)).
#include <nanobind/nanobind.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "DeepLearning/Implementation/Tensor/RaggedTensorDescriptor.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/RaggedExpression.h"
#include "bindings/python/src/core/cast.h"

namespace nb = nanobind;
namespace pybind = Thor::PythonBindings;
using namespace nb::literals;

using ThorImplementation::AttentionExtraOperands;
using ThorImplementation::AttentionMaskKind;
using ThorImplementation::AttentionOptions;
using ThorImplementation::DataType;
using ThorImplementation::Expression;
using ThorImplementation::RaggedExpression;
using ThorImplementation::RaggedTensorDescriptor;

namespace {

std::optional<DataType> optionalDataType(const nb::object& obj, const char* what) {
    if (obj.is_none()) return std::nullopt;
    return pybind::castOrTypeError<DataType>(obj, what, "thor.DataType or None", false);
}

// A Python callable from Expression to Expression, as a C++ mapper.
std::function<Expression(const Expression&)> mapperFromPython(nb::callable fn) {
    return [fn](const Expression& values) {
        nb::object result = fn(nb::cast(values));
        return pybind::castOrTypeError<Expression>(
            result, "RaggedExpression.map_values() callable return value", "thor.physical.Expression", false);
    };
}

// The other operand of a binary op: a RaggedExpression on the same partition, or an Expression or number broadcast
// over every value.
template <typename Op>
RaggedExpression binary(const RaggedExpression& self, nb::handle other, Op op, const char* name) {
    if (nb::isinstance<RaggedExpression>(other)) {
        const RaggedExpression& rhs = nb::cast<const RaggedExpression&>(other);
        return op(self, rhs);
    }
    const Expression rhs = pybind::castOrTypeError<Expression>(
        other, std::string("RaggedExpression.") + name + "() operand", "thor.physical.RaggedExpression, Expression or float", true);
    return self.mapValues([&](const Expression& values) { return op(values, rhs); });
}

template <typename Op>
RaggedExpression reflected(const RaggedExpression& self, nb::handle other, Op op, const char* name) {
    const Expression lhs = pybind::castOrTypeError<Expression>(
        other, std::string("RaggedExpression.") + name + "() operand", "thor.physical.Expression or float", true);
    return self.mapValues([&](const Expression& values) { return op(lhs, values); });
}

using Operand = std::variant<RaggedExpression, Expression>;

Operand attentionOperand(nb::handle obj, const char* name) {
    if (nb::isinstance<RaggedExpression>(obj)) return nb::cast<RaggedExpression>(obj);
    return pybind::castOrTypeError<Expression>(
        obj, std::string("RaggedExpression.scaled_dot_product_attention() argument '") + name + "'",
        "thor.physical.RaggedExpression or thor.physical.Expression", false);
}

}  // namespace

void bind_physical_ragged_expression(nb::module_& physical) {
    auto ragged = nb::class_<RaggedExpression>(physical, "RaggedExpression", R"nbdoc(
Packed values on a row partition: row b's values are rows offsets[b] .. offsets[b + 1] of the packed [T, ...] values,
T = batch_size * max_values_per_row. Valuewise ops keep the partition; segment ops reduce or normalize within each row.
Two ragged operands of one op must share the partition (the same offsets expression). A ragged CustomLayer's
build(context) gets its ragged inputs as these from context.ragged(name).
)nbdoc");

    ragged.def(
        "__init__",
        [](RaggedExpression* self,
           const Expression& values,
           const Expression& offsets,
           DataType values_dtype,
           std::vector<uint64_t> trailing_dimensions,
           uint64_t batch_size,
           uint64_t max_values_per_row,
           DataType offsets_dtype) {
            if (batch_size == 0 || max_values_per_row == 0)
                throw nb::value_error("RaggedExpression requires batch_size > 0 and max_values_per_row > 0.");
            new (self) RaggedExpression(values,
                                        offsets,
                                        RaggedTensorDescriptor(values_dtype,
                                                               trailing_dimensions,
                                                               batch_size,
                                                               batch_size * max_values_per_row,
                                                               max_values_per_row,
                                                               offsets_dtype));
        },
        "values"_a,
        "offsets"_a,
        "values_dtype"_a,
        "trailing_dimensions"_a,
        "batch_size"_a,
        "max_values_per_row"_a,
        "offsets_dtype"_a = DataType::UINT32,
        R"nbdoc(
Ragged values from a packed values expression [batch_size * max_values_per_row, *trailing_dimensions] and its [B + 1]
row offsets expression.
)nbdoc");

    ragged.def_prop_ro("values", &RaggedExpression::getValues, "The packed values, bounded to the active rows.");
    ragged.def_prop_ro("offsets", &RaggedExpression::getOffsets, "The row partition's [B + 1] offsets.");
    ragged.def_prop_ro("batch_size", &RaggedExpression::getBatchSize);
    ragged.def_prop_ro("max_values_per_row", &RaggedExpression::getMaxValuesPerRow);
    ragged.def_prop_ro("max_total_values", &RaggedExpression::getMaxTotalValues);
    ragged.def_prop_ro("trailing_dimensions", &RaggedExpression::getTrailingDimensions);
    ragged.def_prop_ro("values_dtype", &RaggedExpression::getValuesDataType);
    ragged.def_prop_ro("offsets_dtype", &RaggedExpression::getOffsetsDataType);

    ragged.def(
        "map_values",
        [](const RaggedExpression& self, nb::callable fn) { return self.mapValues(mapperFromPython(std::move(fn))); },
        "fn"_a,
        R"nbdoc(Apply fn (Expression -> Expression, shape-preserving on the packed rows) to the values; the partition stays.)nbdoc");

    ragged.def("__add__", [](const RaggedExpression& a, nb::handle b) {
        return binary(a, b, [](const auto& x, const auto& y) { return x + y; }, "__add__");
    });
    ragged.def("__sub__", [](const RaggedExpression& a, nb::handle b) {
        return binary(a, b, [](const auto& x, const auto& y) { return x - y; }, "__sub__");
    });
    ragged.def("__mul__", [](const RaggedExpression& a, nb::handle b) {
        return binary(a, b, [](const auto& x, const auto& y) { return x * y; }, "__mul__");
    });
    ragged.def("__truediv__", [](const RaggedExpression& a, nb::handle b) {
        return binary(a, b, [](const auto& x, const auto& y) { return x / y; }, "__truediv__");
    });
    ragged.def("__radd__", [](const RaggedExpression& a, nb::handle b) {
        return reflected(a, b, [](const Expression& x, const Expression& y) { return x + y; }, "__radd__");
    });
    ragged.def("__rsub__", [](const RaggedExpression& a, nb::handle b) {
        return reflected(a, b, [](const Expression& x, const Expression& y) { return x - y; }, "__rsub__");
    });
    ragged.def("__rmul__", [](const RaggedExpression& a, nb::handle b) {
        return reflected(a, b, [](const Expression& x, const Expression& y) { return x * y; }, "__rmul__");
    });
    ragged.def("__rtruediv__", [](const RaggedExpression& a, nb::handle b) {
        return reflected(a, b, [](const Expression& x, const Expression& y) { return x / y; }, "__rtruediv__");
    });
    ragged.def("__neg__", [](const RaggedExpression& a) { return a.mapValues([](const Expression& x) { return -x; }); });

    ragged.def("abs", &RaggedExpression::abs);
    ragged.def("exp", &RaggedExpression::exp);
    ragged.def("log", &RaggedExpression::ln);
    ragged.def("relu", &RaggedExpression::relu);
    ragged.def("softmax", &RaggedExpression::softmax, "Softmax over each value's trailing channels.");
    ragged.def("log_softmax", &RaggedExpression::log_softmax, "Log-softmax over each value's trailing channels.");
    ragged.def("cast", &RaggedExpression::cast, "dtype"_a);
    ragged.def("slice_last_dimension", &RaggedExpression::sliceLastDimension, "start"_a, "length"_a);
    ragged.def("transpose_trailing_dimensions", &RaggedExpression::transposeTrailingDimensions);
    ragged.def(
        "rms_norm",
        [](const RaggedExpression& self, const Expression& scale, double epsilon, nb::object compute_dtype, nb::object output_dtype) {
            return self.rmsNorm(scale,
                                epsilon,
                                optionalDataType(compute_dtype, "RaggedExpression.rms_norm() argument 'compute_dtype'"),
                                optionalDataType(output_dtype, "RaggedExpression.rms_norm() argument 'output_dtype'"));
        },
        "scale"_a,
        "epsilon"_a = 1.0e-5,
        "compute_dtype"_a.none() = nb::none(),
        "output_dtype"_a.none() = nb::none());
    ragged.def(
        "layer_norm",
        [](const RaggedExpression& self,
           const Expression& scale,
           const Expression& bias,
           double epsilon,
           nb::object compute_dtype,
           nb::object output_dtype) {
            return self.layerNorm(scale,
                                  bias,
                                  epsilon,
                                  optionalDataType(compute_dtype, "RaggedExpression.layer_norm() argument 'compute_dtype'"),
                                  optionalDataType(output_dtype, "RaggedExpression.layer_norm() argument 'output_dtype'"));
        },
        "scale"_a,
        "bias"_a,
        "epsilon"_a = 1.0e-5,
        "compute_dtype"_a.none() = nb::none(),
        "output_dtype"_a.none() = nb::none());

    ragged.def("segment_sum", &RaggedExpression::segment_sum, "Per-row sum: a dense [B, *trailing_dimensions] Expression.");
    ragged.def("segment_min", &RaggedExpression::segment_min, "Per-row minimum: a dense [B, *trailing_dimensions] Expression.");
    ragged.def("segment_max", &RaggedExpression::segment_max, "Per-row maximum: a dense [B, *trailing_dimensions] Expression.");
    ragged.def("segment_mean", &RaggedExpression::segment_mean, "Per-row mean: a dense [B, *trailing_dimensions] Expression.");
    ragged.def("segment_softmax", &RaggedExpression::segment_softmax, "Softmax across each row's values.");
    ragged.def("segment_log_softmax", &RaggedExpression::segment_log_softmax, "Log-softmax across each row's values.");

    ragged.def_static(
        "scaled_dot_product_attention",
        [](nb::handle q_obj,
           nb::handle k_obj,
           nb::handle v_obj,
           nb::object value_head_dim_obj,
           AttentionMaskKind mask_kind,
           int64_t diagonal_left_bound,
           int64_t diagonal_right_bound,
           nb::object attention_scale_obj,
           bool use_alibi_mask,
           nb::object bias_obj,
           float dropout_probability,
           nb::object dropout_seed_obj,
           nb::object dropout_offset_obj,
           nb::object output_dtype_obj,
           nb::object compute_dtype_obj) -> nb::object {
            const char* who = "RaggedExpression.scaled_dot_product_attention()";
            AttentionOptions options;
            options.mask_kind = mask_kind;
            options.diagonal_left_bound = diagonal_left_bound;
            options.diagonal_right_bound = diagonal_right_bound;
            if (!attention_scale_obj.is_none())
                options.attention_scale = static_cast<float>(pybind::castArgument<double>(
                    attention_scale_obj, who, "attention_scale", "float or None", true));
            options.use_alibi_mask = use_alibi_mask;
            options.dropout_probability = dropout_probability;
            options.output_dtype = optionalDataType(output_dtype_obj, "RaggedExpression.scaled_dot_product_attention() argument 'output_dtype'");
            options.compute_dtype =
                optionalDataType(compute_dtype_obj, "RaggedExpression.scaled_dot_product_attention() argument 'compute_dtype'");

            AttentionExtraOperands extra;
            if (!bias_obj.is_none())
                extra.score_bias = pybind::castOrTypeError<Expression>(
                    bias_obj, "RaggedExpression.scaled_dot_product_attention() argument 'bias'", "thor.physical.Expression", false);
            if (dropout_seed_obj.is_none() != dropout_offset_obj.is_none())
                throw nb::value_error("dropout_seed and dropout_offset must be given together.");
            if (!dropout_seed_obj.is_none()) {
                extra.dropout_seed = pybind::castOrTypeError<Expression>(
                    dropout_seed_obj, "RaggedExpression.scaled_dot_product_attention() argument 'dropout_seed'", "thor.physical.Expression", false);
                extra.dropout_offset = pybind::castOrTypeError<Expression>(
                    dropout_offset_obj, "RaggedExpression.scaled_dot_product_attention() argument 'dropout_offset'", "thor.physical.Expression", false);
            }

            const Operand q = attentionOperand(q_obj, "q");
            const Operand k = attentionOperand(k_obj, "k");
            const Operand v = attentionOperand(v_obj, "v");
            if (k.index() != v.index())
                throw nb::type_error("RaggedExpression.scaled_dot_product_attention(): k and v must both be ragged or both dense.");
            const bool raggedQuery = std::holds_alternative<RaggedExpression>(q);
            const bool raggedKeyValue = std::holds_alternative<RaggedExpression>(k);
            if (!raggedQuery && !raggedKeyValue)
                throw nb::type_error(
                    "RaggedExpression.scaled_dot_product_attention() needs a ragged side; use Expression.scaled_dot_product_attention "
                    "for dense attention.");
            if (raggedQuery && raggedKeyValue)
                return nb::cast(RaggedExpression::scaledDotProductAttention(
                    std::get<RaggedExpression>(q), std::get<RaggedExpression>(k), std::get<RaggedExpression>(v), options, extra));
            if (raggedQuery) {
                if (value_head_dim_obj.is_none())
                    throw nb::value_error(
                        "RaggedExpression.scaled_dot_product_attention(): a dense v needs value_head_dim (its last dimension).");
                const uint64_t value_head_dim =
                    pybind::castArgument<uint64_t>(value_head_dim_obj, who, "value_head_dim", "positive int or None", false);
                return nb::cast(RaggedExpression::scaledDotProductAttention(
                    std::get<RaggedExpression>(q), std::get<Expression>(k), std::get<Expression>(v), value_head_dim, options, extra));
            }
            return nb::cast(RaggedExpression::scaledDotProductAttention(
                std::get<Expression>(q), std::get<RaggedExpression>(k), std::get<RaggedExpression>(v), options, extra));
        },
        "q"_a,
        "k"_a,
        "v"_a,
        nb::kw_only(),
        "value_head_dim"_a.none() = nb::none(),
        "mask_kind"_a = AttentionMaskKind::None,
        "diagonal_left_bound"_a = 0,
        "diagonal_right_bound"_a = 0,
        "attention_scale"_a.none() = nb::none(),
        "use_alibi_mask"_a = false,
        "bias"_a.none() = nb::none(),
        "dropout_probability"_a = 0.0f,
        "dropout_seed"_a.none() = nb::none(),
        "dropout_offset"_a.none() = nb::none(),
        "output_dtype"_a.none() = nb::none(),
        "compute_dtype"_a.none() = nb::none(),
        R"nbdoc(
Scaled dot-product attention by row: row b of q attends to row b of k and v (cuDNN SDPA).

A ragged operand is packed tokens [T, H, D] on its row partition; k and v are both ragged on one partition or both
dense, and q is ragged on its own partition (cross attention), on k's (self attention), or dense. A dense operand is
[B, S, H, D]. At least one side is ragged. Each ragged side's per-row maximum (cuDNN's S) is its max_values_per_row.
The result is on q's side: ragged on q's partition [T_q, H_q, D_v], or dense [B, S_q, H_q, D_v]. With a dense v,
value_head_dim is its last dimension. bias is an additive score bias; dropout needs dropout_seed and dropout_offset.
)nbdoc");
}

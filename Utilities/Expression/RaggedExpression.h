#pragma once

#include "DeepLearning/Implementation/Tensor/RaggedTensorDescriptor.h"
#include "Utilities/Expression/Expression.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace ThorImplementation {

struct RaggedExpressionRuntimeExtent {
    // The active value count is element activeValueCountIndex of activeValueCountSource: the row-partition offsets
    // at index B, or a one-element active-count input at index 0. No view expression.
    Expression activeValueCountSource = Expression::constantScalar(0.0);
    uint64_t activeValueCountIndex = 0;
    uint64_t maxActiveValues = 0;
    uint64_t elementsPerValue = 1;

    [[nodiscard]] bool isInitialized() const { return maxActiveValues != 0 && elementsPerValue != 0; }
    [[nodiscard]] uint64_t maxLaunchElements() const;
};

// An attention's optional runtime operands: an additive score bias (forward only when a side is ragged: cuDNN's ragged
// backward has no bias gradient), and dropout's Philox seed and offset, INT64 runtime scalars, both or neither.
struct AttentionExtraOperands {
    std::optional<Expression> score_bias;
    std::optional<Expression> dropout_seed;
    std::optional<Expression> dropout_offset;
};

class RaggedExpression {
   public:
    RaggedExpression() = default;
    // partition_input is the physical structural carrier selected by placement.
    // DEVICE_ACTIVE_COUNT is valid for partition-preserving valuewise operations;
    // row-indexed operations explicitly require DEVICE_OFFSETS.
    RaggedExpression(Expression values,
                     Expression partition_input,
                     RaggedTensorDescriptor descriptor,
                     RaggedRuntimeExtentSource runtime_extent_source = RaggedRuntimeExtentSource::DEVICE_OFFSETS);

    [[nodiscard]] static RaggedExpression input(const std::string& logical_name, const RaggedTensorDescriptor& descriptor);
    [[nodiscard]] static RaggedExpression input(
        const std::string& values_name,
        const std::string& partition_input_name,
        const RaggedTensorDescriptor& descriptor,
        RaggedRuntimeExtentSource runtime_extent_source = RaggedRuntimeExtentSource::DEVICE_OFFSETS);

    [[nodiscard]] bool isInitialized() const { return initialized; }

    [[nodiscard]] const Expression& getValues() const;
    [[nodiscard]] const Expression& getOffsets() const;
    [[nodiscard]] const RaggedTensorDescriptor& getDescriptor() const;
    [[nodiscard]] const RaggedExpressionRuntimeExtent& getRuntimeExtent() const;

    [[nodiscard]] DataType getValuesDataType() const { return getDescriptor().getValuesDataType(); }
    [[nodiscard]] DataType getOffsetsDataType() const { return getDescriptor().getOffsetsDataType(); }
    [[nodiscard]] uint64_t getBatchSize() const { return getDescriptor().getBatchSize(); }
    [[nodiscard]] uint64_t getMaxTotalValues() const { return getDescriptor().getMaxTotalValues(); }
    [[nodiscard]] bool hasMaxValuesPerRow() const { return getDescriptor().hasMaxValuesPerRow(); }
    [[nodiscard]] uint64_t getMaxValuesPerRow() const { return getDescriptor().getMaxValuesPerRow(); }
    [[nodiscard]] std::vector<uint64_t> getValuesDimensions() const { return getDescriptor().getValuesDimensions(); }
    [[nodiscard]] std::vector<uint64_t> getTrailingDimensions() const { return getDescriptor().getTrailingDimensions(); }

    [[nodiscard]] std::set<std::string> getInputNames() const;
    [[nodiscard]] std::set<std::string> getMetadataInputNames() const;
    [[nodiscard]] std::set<std::string> getDifferentiableInputNames() const;

    [[nodiscard]] RaggedExpression withValues(Expression new_values, RaggedTensorDescriptor new_descriptor) const;
    // Apply an arbitrary shape-preserving value expression while keeping the row partition
    // structural. The mapper receives the unwrapped packed values graph; the returned
    // RaggedExpression re-applies the device-side runtime-extent marker around the whole
    // mapped expression so downstream Expression fusion remains available.
    [[nodiscard]] RaggedExpression mapValues(const std::function<Expression(const Expression&)>& mapper) const;
    [[nodiscard]] RaggedExpression sliceTrailingDimension(uint64_t trailing_axis, uint64_t start, uint64_t length) const;
    [[nodiscard]] RaggedExpression sliceLastDimension(uint64_t start, uint64_t length) const;
    // Swap the final two trailing value dimensions while preserving the packed row axis.
    // This is represented as an internal strided view under RAGGED_VALUEWISE_EXTENT so
    // materialization, when required by a consumer/output, is limited to active rows.
    [[nodiscard]] RaggedExpression transposeTrailingDimensions() const;
    [[nodiscard]] RaggedExpression cast(DataType output_dtype) const;
    // Normalize channels independently at each logical timestep while preserving
    // the row partition.
    [[nodiscard]] RaggedExpression rmsNorm(const Expression& scale,
                                           double epsilon = 1.0e-5,
                                           std::optional<DataType> compute_dtype = std::nullopt,
                                           std::optional<DataType> output_dtype = std::nullopt) const;
    [[nodiscard]] RaggedExpression layerNorm(const Expression& scale,
                                             const Expression& bias,
                                             double epsilon = 1.0e-5,
                                             std::optional<DataType> compute_dtype = std::nullopt,
                                             std::optional<DataType> output_dtype = std::nullopt) const;

    // Thor's direct convolution (DIRECT_CONV1D) along each row: stride 1, `pre_padding` zeros before each row
    // (0 ... dilation * (kernel_width - 1); causal is all of it, same half of it) and the rest after, so every row keeps
    // its length. filter [output_channels, C / groups, kernel_width], an optional bias [output_channels], then
    // `epilogue`, a pointwise expression of the input "z" (convolution + bias, FP32) run in the same kernel. Requires
    // device offsets.
    [[nodiscard]] RaggedExpression directConv1d(const Expression& filter,
                                                const std::optional<Expression>& bias,
                                                uint64_t output_channels,
                                                uint64_t kernel_width,
                                                uint32_t dilation,
                                                uint32_t pre_padding,
                                                uint64_t groups = 1,
                                                const std::optional<Expression>& epilogue = std::nullopt,
                                                std::optional<DataType> output_dtype = std::nullopt) const;

    // A GEMM by column group on the packed values, in one stage and only over the active values: with g groups and
    // values [A, g * k], group j's k columns times its own matrix, into columns j * n ... of the result [A, g * n]
    // (output_columns = g * n). group_matrices is the groups' [k, n] matrices one after another, [g * k, n]. Its
    // gradients are GEMMs by column group too: the values' written straight into their layout, and the matrices' as
    // [g * k, n]. One group is the ordinary packed-row matmul. A grouped mixConv1d's products (the tap planes, group by
    // group) are this.
    [[nodiscard]] RaggedExpression columnGroupMatmul(const Expression& group_matrices,
                                                     uint32_t groups,
                                                     uint64_t output_columns,
                                                     std::optional<DataType> compute_dtype = std::nullopt,
                                                     std::optional<DataType> output_dtype = std::nullopt) const;

    // The fold (DirectConv1dSource.h): these values are tap planes, [A, kernel_width * output_channels] with tap k's
    // plane in channels k * output_channels ..., and
    //   output[t, c] = epilogue(bias[c] + sum over k of planes[t - pre_padding + k * dilation, k * output_channels + c])
    // with a tap outside t's row reading zero. `epilogue` as for directConv1d. Requires device offsets.
    // Its gradients are the unfold's (the planes' and the bias's), with the epilogue's derivative taken at the output:
    // for no epilogue, max(z, 0) (0 at z == 0) and epilogues whose derivative reads only their result (tanh). Others
    // throw when their backward is compiled, until the fold keeps its pre-activation.
    // With groups (which divide output_channels; m = output_channels / groups) the planes are laid by group, as a GEMM
    // by column group writes them: plane k of channel c at column (c / m) * kernel_width * m + k * m + c mod m.
    [[nodiscard]] RaggedExpression foldTapPlanes(const std::optional<Expression>& bias,
                                                 uint64_t output_channels,
                                                 uint64_t kernel_width,
                                                 uint32_t dilation,
                                                 uint32_t pre_padding,
                                                 const std::optional<Expression>& epilogue = std::nullopt,
                                                 std::optional<DataType> output_dtype = std::nullopt,
                                                 uint64_t groups = 1) const;
    // A channel-mixing convolution along each row (groups = 1; stride 1, padding as directConv1d) as one GEMM and a
    // fold: planes = values [A, C_in] x filter_planes [C_in, kernel_width * output_channels], then foldTapPlanes.
    // filter_planes[ci, k * output_channels + co] is the weight of input channel ci in tap k of output channel co (a
    // [C_out, C_in, R] filter's element [co, ci, k]). compute_dtype is the GEMM's (std::nullopt: the values' dtype's
    // default; TF32 for tensor cores on FP32 values).
    // With groups (dividing both channel counts; cg = C_in / groups, m = output_channels / groups) each group's cg input
    // channels mix into its own m outputs: the GEMM is by column group (columnGroupMatmul) and filter_planes is
    // [C_in, kernel_width * m], filter_planes[ci, k * m + c] being the weight of input channel ci in tap k of output
    // channel (ci / cg) * m + c (a [C_out, cg, R] filter's element [(ci / cg) * m + c, ci mod cg, k]).
    [[nodiscard]] RaggedExpression mixConv1d(const Expression& filter_planes,
                                             const std::optional<Expression>& bias,
                                             uint64_t output_channels,
                                             uint64_t kernel_width,
                                             uint32_t dilation,
                                             uint32_t pre_padding,
                                             const std::optional<Expression>& epilogue = std::nullopt,
                                             std::optional<DataType> compute_dtype = std::nullopt,
                                             std::optional<DataType> output_dtype = std::nullopt,
                                             uint64_t groups = 1) const;

    // Scaled dot-product attention (cuDNN SDPA) by row: row b of q attends to row b of k and v. A ragged operand's values
    // are packed tokens [T, H, D]; k and v share one row partition, and q's is that one (self attention) or another of
    // the same batch (cross attention). A dense operand is [B, S, H, D], every row S long (the stage gives it its uniform
    // partition). q's H is a multiple of k's, q's D is k's, and k's H is v's. The result is on q's side: ragged on q's
    // partition, [T_q, H_q, D_v], or dense [B, S_q, H_q, D_v].
    // A ragged side's per-row maximum sequence length (cuDNN's S) is its partition's max_values_per_row, else its
    // capacity. `options` gives the mask, scale, dropout probability and dtypes; attention is token-major, so its layouts
    // are not used, and it must leave the ragged max-sequence lengths and padding mask alone. `extra` gives the score bias
    // and dropout's seed and offset. Requires device offsets.
    // Ragged q against dense k and v takes v's D (value_head_dim), which the ragged result's values need before the
    // plan has shapes; a wrong one fails when the plan is compiled with them.
    [[nodiscard]] static RaggedExpression scaledDotProductAttention(const RaggedExpression& q,
                                                                    const RaggedExpression& k,
                                                                    const RaggedExpression& v,
                                                                    AttentionOptions options = {},
                                                                    const AttentionExtraOperands& extra = {});
    [[nodiscard]] static RaggedExpression scaledDotProductAttention(const RaggedExpression& q,
                                                                    const Expression& k,
                                                                    const Expression& v,
                                                                    uint64_t value_head_dim,
                                                                    AttentionOptions options = {},
                                                                    const AttentionExtraOperands& extra = {});
    [[nodiscard]] static Expression scaledDotProductAttention(const Expression& q,
                                                              const RaggedExpression& k,
                                                              const RaggedExpression& v,
                                                              AttentionOptions options = {},
                                                              const AttentionExtraOperands& extra = {});

    [[nodiscard]] RaggedExpression operator+(const RaggedExpression& other) const;
    [[nodiscard]] RaggedExpression operator-(const RaggedExpression& other) const;
    [[nodiscard]] RaggedExpression operator*(const RaggedExpression& other) const;
    [[nodiscard]] RaggedExpression operator/(const RaggedExpression& other) const;

    [[nodiscard]] RaggedExpression equal(const RaggedExpression& other) const;
    [[nodiscard]] RaggedExpression notEqual(const RaggedExpression& other) const;
    [[nodiscard]] RaggedExpression lessThan(const RaggedExpression& other) const;
    [[nodiscard]] RaggedExpression lessEqual(const RaggedExpression& other) const;
    [[nodiscard]] RaggedExpression greaterThan(const RaggedExpression& other) const;
    [[nodiscard]] RaggedExpression greaterEqual(const RaggedExpression& other) const;

    [[nodiscard]] RaggedExpression abs() const;
    [[nodiscard]] RaggedExpression exp() const;
    [[nodiscard]] RaggedExpression ln() const;
    [[nodiscard]] RaggedExpression log() const { return ln(); }
    [[nodiscard]] RaggedExpression relu() const;

    // Ordinary ragged softmax normalizes the final trailing dimension independently
    // for every active packed value and every preceding trailing coordinate.
    [[nodiscard]] RaggedExpression softmax() const;
    [[nodiscard]] RaggedExpression log_softmax() const;
    [[nodiscard]] Expression reduce_sum() const;

    [[nodiscard]] Expression segment_sum() const;
    [[nodiscard]] Expression segment_min() const;
    [[nodiscard]] Expression segment_max() const;
    [[nodiscard]] Expression segment_mean() const;
    [[nodiscard]] RaggedExpression segment_softmax() const;
    [[nodiscard]] RaggedExpression segment_log_softmax() const;
    [[nodiscard]] RaggedExpression segment_broadcast(const Expression& per_segment_values,
                                                      const RaggedTensorDescriptor& output_descriptor) const;

   private:
    // `values` is the unwrapped value graph used to compose ragged operations.
    // `executionValues` is an identity marker carrying the device-side logical extent
    // and is the expression exposed for materialization/execution.
    Expression values = Expression::constantScalar(0.0);
    Expression executionValues = Expression::constantScalar(0.0);
    Expression offsets = Expression::constantScalar(0.0);
    RaggedTensorDescriptor descriptor;
    RaggedExpressionRuntimeExtent runtimeExtent;
    RaggedRuntimeExtentSource runtimeExtentSource = RaggedRuntimeExtentSource::DEVICE_OFFSETS;
    bool initialized = false;

    RaggedExpression(Expression values,
                     Expression partition_input,
                     RaggedTensorDescriptor descriptor,
                     RaggedExpressionRuntimeExtent runtime_extent,
                     RaggedRuntimeExtentSource runtime_extent_source);

    [[nodiscard]] RaggedExpression unaryValuewise(ExprOp op, const char* op_name) const;
    [[nodiscard]] RaggedExpression binaryValuewise(const RaggedExpression& other, ExprOp op, const char* op_name) const;
    [[nodiscard]] Expression segmentTotalBroadcast(ScanOp op, const char* op_name) const;
    [[nodiscard]] Expression segmentDenseBroadcast(const Expression& per_segment_values,
                                                     bool normalize_by_segment_length,
                                                     std::optional<uint64_t> elements_per_value_override = std::nullopt) const;

    void validateInitialized(const char* caller) const;
    // An attention operand's trailing [H, D], and its side's per-row maximum sequence length.
    [[nodiscard]] std::pair<uint64_t, uint64_t> attentionHeadsAndDim(const char* operand) const;
    [[nodiscard]] uint64_t attentionMaxSequenceLength() const;
    static Expression attentionByRow(const Expression& q,
                                     const Expression& k,
                                     const Expression& v,
                                     const RaggedExpression* ragged_q,
                                     const RaggedExpression* ragged_kv,
                                     AttentionOptions options,
                                     const AttentionExtraOperands& extra);
    void requireDeviceOffsets(const char* caller) const;
    static void validateDescriptor(const RaggedTensorDescriptor& descriptor);
    static RaggedExpressionRuntimeExtent makeRuntimeExtent(const Expression& partition_input,
                                                           const RaggedTensorDescriptor& descriptor,
                                                           RaggedRuntimeExtentSource source);
    static Expression markExecutionValues(const Expression& values,
                                          const Expression& partition_input,
                                          const RaggedTensorDescriptor& descriptor,
                                          RaggedRuntimeExtentSource source);
    static uint64_t elementsPerValue(const RaggedTensorDescriptor& descriptor);
    static RaggedTensorDescriptor descriptorWithValuesDataType(const RaggedTensorDescriptor& descriptor, DataType values_dtype);
    static RaggedTensorDescriptor descriptorWithValuesDescriptor(const RaggedTensorDescriptor& descriptor,
                                                                 const TensorDescriptor& values_descriptor);
    static void requireSameOffsetsObject(const RaggedExpression& lhs, const RaggedExpression& rhs, const char* op_name);
    static void requireSameValueShape(const RaggedExpression& lhs, const RaggedExpression& rhs, const char* op_name);
};

[[nodiscard]] RaggedExpression cast(const RaggedExpression& input, DataType output_dtype);
[[nodiscard]] RaggedExpression abs(const RaggedExpression& input);
[[nodiscard]] RaggedExpression exp(const RaggedExpression& input);
[[nodiscard]] RaggedExpression log(const RaggedExpression& input);
[[nodiscard]] RaggedExpression relu(const RaggedExpression& input);
[[nodiscard]] RaggedExpression softmax(const RaggedExpression& input);
[[nodiscard]] RaggedExpression log_softmax(const RaggedExpression& input);
[[nodiscard]] Expression segment_sum(const RaggedExpression& input);
[[nodiscard]] Expression segment_min(const RaggedExpression& input);
[[nodiscard]] Expression segment_max(const RaggedExpression& input);
[[nodiscard]] Expression segment_mean(const RaggedExpression& input);
[[nodiscard]] RaggedExpression segment_softmax(const RaggedExpression& input);
[[nodiscard]] RaggedExpression segment_log_softmax(const RaggedExpression& input);

}  // namespace ThorImplementation

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/StageScratch.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/CompiledStagePayload.h"
#include "Utilities/Expression/ConvolutionSpatial.h"
#include "Utilities/Expression/DirectConv1d.h"
#include "Utilities/Expression/DirectConv1dEpilogue.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/RaggedMixConv1d.h"
#include "Utilities/Expression/StampedStage.h"
#include "Utilities/TensorOperations/Ragged/RaggedPartitionRequirement.h"

namespace ThorImplementation {

// The output dimensions of a DIRECT_CONV1D node for its input and filter dimensions: dense [N, C_in, W] ->
// [N, C_out, W_out]; ragged [A, C_in] -> [A, C_out]. Throws std::runtime_error when they do not fit its metadata.
[[nodiscard]] std::vector<uint64_t> inferDirectConv1dOutputDims(const ExprNode& node,
                                                                 const std::vector<uint64_t>& input_dims,
                                                                 const std::vector<uint64_t>& filter_dims);

// A DIRECT_CONV1D stage as compiled: what the node fixes. The channel counts and widths of a dense stage come from its
// tensors when it is stamped.
// The filter width from which a ragged depthwise backward stage runs the wide form's kernels
// (DirectConv1d::wideBackwardPreferred): DirectConv1d::kWideBackwardMinTaps, or what a test or the benchmark set
// (any width from DirectConv1d::kWideTapChunk; above 64 for never below the widths that need it; std::nullopt restores
// the measured one). Read when a backward stage is stamped.
[[nodiscard]] uint32_t raggedWideBackwardMinTaps();
void setRaggedWideBackwardMinTapsForTests(std::optional<uint32_t> taps);

struct CompiledDirectConv1d : public CompiledStagePayload {
    DataType input_dtype = DataType::FP32;
    DataType filter_dtype = DataType::FP32;
    DataType output_dtype = DataType::FP32;
    DirectConv1dBias bias = 0.0;  // a tensor's dtype (stage input 2), or a constant
    DataType offsets_dtype = DataType::UINT32;
    // Ragged only: the offsets' stage input slot, and the partition's capacities.
    uint32_t ragged_offsets_input_slot = UINT32_MAX;
    uint64_t ragged_batch_size = 0;
    uint64_t ragged_max_active_values = 0;
    uint64_t input_channels = 0;   // ragged; 0 for dense
    uint64_t output_channels = 0;  // ragged; 0 for dense
    uint64_t kernel_width = 0;
    uint64_t groups = 1;
    ConvolutionSpatial1d spatial{};
    std::string epilogue_json;
    DirectConv1d::Epilogue epilogue;  // the kernel's, from epilogue_json and the bias
    // A fold (ragged): the input is the tap planes [A, R * C_out] (input_channels = R * C_out), there is no filter
    // input, and the stage's local inputs are the planes (0), the bias when it is a tensor, then the offsets.
    bool fold = false;
    // A fold in a forward compiled to retain it: the kernel also stores its pre-activation z [A, C_out] in the output
    // dtype, to a tensor the stamped stage owns (not a stage output). preactivation_node is the node of the forward
    // expression it is retained for.
    bool keep_preactivation = false;
    uint32_t preactivation_node = UINT32_MAX;
    // A ragged channel-mixing convolution in one stage (ExprNode::direct_conv1d_mix; RaggedMixConv1d.h): the packed
    // GEMM on the filter [C_in, R * C_out / groups] and the fold, over chunks of the taps. Not a fold: its local inputs
    // are a convolution's (x, the filter, the bias when it is a tensor, the offsets). input_channels is 0: C_in is
    // x's, known when the stage is stamped. It keeps its pre-activation as a fold does.
    bool mix = false;
    std::optional<DataType> mix_gemm_compute_dtype;
    // A mixing stage of a backward that holds dW without dX reads no filter, and one that holds dX without dW no x:
    // that operand of its routes is a scalar constant, and the stage's local inputs are the others, in their order. A
    // forward mixing stage has both.
    bool mix_has_input = true;
    bool mix_has_filter = true;

    [[nodiscard]] bool ragged() const noexcept { return ragged_offsets_input_slot != UINT32_MAX; }
    [[nodiscard]] bool hasBiasTensor() const noexcept { return std::holds_alternative<DataType>(bias); }
    [[nodiscard]] RaggedPartitionRequirement raggedPartitionRequirement() const noexcept override {
        return ragged() ? (RaggedPartitionRequirement::HOST_EXTENT | RaggedPartitionRequirement::DEVICE_OFFSETS)
                        : RaggedPartitionRequirement::NONE;
    }
    // The stage's output dimensions for its input and filter dimensions. A fold does not read filter_dims. A mixing
    // stage's are [A, C_in] and [C_in, R * C_out / groups].
    [[nodiscard]] std::vector<uint64_t> outputDims(const std::vector<uint64_t>& input_dims,
                                                   const std::vector<uint64_t>& filter_dims) const;
    // 2 * (C_in / groups) * R per output element. A fold: its R adds (filter_dims is not read). A mixing stage: its
    // GEMM's, from its filter [C_in, R * C_out / groups].
    [[nodiscard]] uint64_t flopsPerOutputElement(const std::vector<uint64_t>& filter_dims) const;

    [[nodiscard]] DataType stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const override;
    void addStageParameterFans(StageParameterFanContext& context) const override;
    void checkStageArity(const CompiledExecutionStage& stage) const override;
    [[nodiscard]] std::vector<uint64_t> stageOutputDims(const CompiledExecutionStage& stage,
                                                        size_t output_idx,
                                                        const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    [[nodiscard]] uint64_t stageFlops(const CompiledExecutionStage& stage,
                                      const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    void stampStage(StageStampRequest& request) const override;
    [[nodiscard]] uint64_t stageLogicalBytes(StageLogicalByteTally& tally) const override;
};

// From a DIRECT_CONV1D stage's expression (EquationCompiler::buildDirectConv1dStage's layout). Builds the kernel
// epilogue; throws for what the direct kernels do not cover.
[[nodiscard]] std::shared_ptr<CompiledDirectConv1d> compileDirectConv1dStage(const PhysicalExpression& expr);

// A DIRECT_CONV1D stage bound to its tensors. The kernel is generated and compiled here, when the stage is stamped.
// A ragged stage reads the active value count from the host state published on its offsets at each run.
class StampedDirectConv1d final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::DirectConv1d;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }
    [[nodiscard]] std::optional<uint64_t> runtimeFlopCount() const override { return runtimeLogicalFlopCount(); }

    StampedDirectConv1d(std::shared_ptr<const CompiledDirectConv1d> compiled,
                        Tensor input,
                        Tensor filter,  // an uninitialized tensor for a fold
                        std::optional<Tensor> bias,
                        std::optional<Tensor> offsets,
                        Tensor output,
                        const Stream& stream);

    void run() { runOn(stream); }
    void runOn(Stream& run_stream) const override;

    [[nodiscard]] uint32_t gpuNum() const override { return output.getPlacement().getDeviceNum(); }
    [[nodiscard]] Tensor getOutputTensor() const { return output; }
    // A fold that keeps its pre-activation (compiled().keep_preactivation): z [capacity, C_out] in the output dtype,
    // written by every run with the output. Of it, as of the output, only the active values are written.
    [[nodiscard]] std::optional<Tensor> getPreactivationTensor() const { return preactivation; }
    [[nodiscard]] const CompiledDirectConv1d& compiled() const { return *compiled_stage; }
    // A mixing stage's scratch (the tap planes of one chunk, the running sum and cuBLASLt's workspace), or a ragged
    // depthwise stage's past 64 taps (its filter by tap): a private buffer until the plan binds it to its stream's shared
    // scratch. 0 for the other stages.
    [[nodiscard]] uint64_t scratchBytes() const { return workspace.bytes(); }
    void bindScratchToStream(const Stream& scratch_stream) const override { workspace.bindToStream(scratch_stream); }
    void privatizeScratchForGraphCapture() const override { workspace.privatize("direct_conv1d_mix_graph_capture"); }
    // A mixing stage: how a batch of active_values values cuts its taps.
    [[nodiscard]] std::optional<RaggedMixConv1dBucket> mixBucketFor(uint64_t active_values) const {
        return mix_forward ? std::optional<RaggedMixConv1dBucket>(mix_forward->bucketFor(active_values)) : std::nullopt;
    }
    // The generated kernel's source (for tests and diagnostics).
    [[nodiscard]] const std::string& kernelSource() const;
    // Ragged stages: from the active values the host state publishes (the first valid_example_count rows when
    // non-zero); std::nullopt for dense stages or before a batch has published its partition.
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalFlopCount(uint64_t valid_example_count = 0) const noexcept override;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalByteCount(uint64_t valid_example_count = 0) const noexcept override;

   private:
    [[nodiscard]] std::optional<uint64_t> publishedActiveValues(uint64_t valid_example_count) const noexcept;

    std::shared_ptr<const CompiledDirectConv1d> compiled_stage;
    Tensor input;
    Tensor filter;
    std::optional<Tensor> bias;
    std::optional<Tensor> offsets;
    Tensor output;
    std::optional<Tensor> preactivation;
    Stream stream;
    std::shared_ptr<RaggedDirectConv1dForward> ragged_forward;
    std::shared_ptr<DenseDirectConv1dForward> dense_forward;
    std::shared_ptr<RaggedMixConv1dForward> mix_forward;  // a mixing stage's
    mutable StageScratch workspace;
};

// A DIRECT_CONV1D_BACKWARD_X route's dimensions from its input operand's: the operand's own, but a fold's, whose
// operand is its output y or its pre-activation z [A, C_out] and whose gradient is the planes' [A, R * C_out].
[[nodiscard]] std::vector<uint64_t> directConv1dInputGradientDims(const ExprNode& route, const std::vector<uint64_t>& operand_dims);

// The DIRECT_CONV1D_BACKWARD_* routes of one forward convolution, run by one stage. Local inputs: x (0), the filter (1),
// dY (2), the bias when it is a tensor (3), then the ragged offsets.
// A fold's routes (forward.fold; the unfold kernel): what the epilogue's derivative is taken at (0), dY (1), the bias
// when it is a tensor (2), then the offsets. The input gradient is the planes', [A, R * C_out]. The derivative is taken
// at the fold's output y where the result gives it (Epilogue::result_derivative) or there is none, and at the fold's
// kept pre-activation z where the routes say so (derivative_at_preactivation), both [A, C_out] in dY's dtype.
struct CompiledDirectConv1dBackward : public CompiledStagePayload {
    // The forward as it ran; its output dtype is dY's. Its epilogue's bias operand is dropped when dBias is not asked
    // for (the kernel then writes none). A fold's input dtype is its planes' gradient's (dY's without that route).
    CompiledDirectConv1d forward;
    bool input_gradient = false;   // a DIRECT_CONV1D_BACKWARD_X route
    bool filter_gradient = false;  // a DIRECT_CONV1D_BACKWARD_FILTER route
    bool bias_gradient = false;    // a DIRECT_CONV1D_BACKWARD_BIAS route
    DataType filter_gradient_dtype = DataType::FP32;
    DataType bias_gradient_dtype = DataType::FP32;
    // A fold's: local input 0 is the fold's kept pre-activation, not its output. A mixing stage's
    // (forward.mix): its derivative input is.
    bool derivative_at_preactivation = false;
    // A mixing stage's routes (forward.mix; RaggedMixConv1dBackward runs them): dX, dW or both and, with a bias tensor,
    // dBias of the joined GEMM and fold. Local inputs: x (where dW is held: forward.mix_has_input), the filter (where
    // dX is held: forward.mix_has_filter), dY, the bias when it is a tensor, what the epilogue's derivative is taken at
    // (this slot: the forward's output or its kept pre-activation, [A, C_out] in dY's dtype), then the offsets.
    uint32_t mix_derivative_input_slot = UINT32_MAX;

    [[nodiscard]] bool ragged() const noexcept { return forward.ragged(); }
    [[nodiscard]] RaggedPartitionRequirement raggedPartitionRequirement() const noexcept override {
        return forward.raggedPartitionRequirement();
    }
    [[nodiscard]] uint32_t stageInputCount() const noexcept {
        return gradOutputInput() + 1u + (forward.hasBiasTensor() ? 1u : 0u) + (forward.mix ? 1u : 0u) + (ragged() ? 1u : 0u);
    }
    // The local input that is dY: after the forward's operands the stage reads (a fold's y or z; x and the filter; a
    // mixing stage's x and filter as far as it has them).
    [[nodiscard]] uint32_t gradOutputInput() const noexcept {
        if (forward.fold) return 1u;
        if (forward.mix) return (forward.mix_has_input ? 1u : 0u) + (forward.mix_has_filter ? 1u : 0u);
        return 2u;
    }
    // The forward's filter dimensions from the stage's input dimensions, for flopsPerOutputElement: none for a fold; a
    // mixing stage without a filter input has them from x.
    [[nodiscard]] std::vector<uint64_t> filterDimsFrom(const std::vector<std::vector<uint64_t>>& input_dims) const;
    [[nodiscard]] DataType outputDTypeFor(ExprOp route) const;
    // input_dims: the stage's input dimensions in its input order.
    [[nodiscard]] std::vector<uint64_t> outputDimsFor(ExprOp route, const std::vector<std::vector<uint64_t>>& input_dims) const;
    // dX, dW and recomputing the pre-activation each 2 * (C_in / groups) * R per output element, dBias 1.
    // A mixing stage's: dX and dW each the GEMM's, the derivative 1 and dBias 1 (nothing is recomputed).
    // A fold's: the derivative 1 and dBias 1 (filter_dims is not read); its R stores are no arithmetic.
    [[nodiscard]] uint64_t flopsPerOutputElement(const std::vector<uint64_t>& filter_dims) const;

    [[nodiscard]] DataType stageOutputDType(const CompiledExecutionStage& stage, size_t output_idx) const override;
    void checkStageArity(const CompiledExecutionStage& stage) const override;
    [[nodiscard]] std::vector<uint64_t> stageOutputDims(const CompiledExecutionStage& stage,
                                                        size_t output_idx,
                                                        const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    [[nodiscard]] uint64_t stageFlops(const CompiledExecutionStage& stage,
                                      const std::vector<std::vector<uint64_t>>& stage_input_dims) const override;
    void stampStage(StageStampRequest& request) const override;
    [[nodiscard]] uint64_t stageLogicalBytes(StageLogicalByteTally& tally) const override;
};

// From a DirectConv1dBackward stage's expression (EquationCompiler::buildDirectConv1dBackwardStage's layout, every
// route of the forward merged in). Throws for what the backward kernels do not cover (ragged: depthwise only; dense grouped with dX: where its shared form exists).
[[nodiscard]] std::shared_ptr<CompiledDirectConv1dBackward> compileDirectConv1dBackwardStage(const PhysicalExpression& expr);

// A DirectConv1dBackward stage bound to its tensors: one launch of the backward kernel (plus its finish when the sums
// need one) writes every gradient asked for. dW and dBias are written, not added to. Its scratch is a private buffer
// until the plan binds it to its stream's shared scratch. An empty ragged batch writes zero dW and dBias.
// A fold's: `input` is what the derivative is taken at (y or z) and `filter` an uninitialized tensor; input_grad is the planes' gradient, of which the active
// values are written and nothing past them.
class StampedDirectConv1dBackward final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::DirectConv1dBackward;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }
    [[nodiscard]] std::optional<uint64_t> runtimeFlopCount() const override { return runtimeLogicalFlopCount(); }

    StampedDirectConv1dBackward(std::shared_ptr<const CompiledDirectConv1dBackward> compiled,
                                Tensor input,
                                Tensor filter,
                                Tensor grad_output,
                                std::optional<Tensor> bias,
                                std::optional<Tensor> offsets,
                                std::optional<Tensor> input_grad,
                                std::optional<Tensor> filter_grad,
                                std::optional<Tensor> bias_grad,
                                const Stream& stream,
                                // A mixing stage's: what the derivative is taken at (CompiledDirectConv1dBackward::
                                // mix_derivative_input_slot).
                                std::optional<Tensor> derivative_at = std::nullopt);

    void run() { runOn(stream); }
    void runOn(Stream& run_stream) const override;

    [[nodiscard]] uint32_t gpuNum() const override { return grad_output.getPlacement().getDeviceNum(); }
    [[nodiscard]] const CompiledDirectConv1dBackward& compiled() const { return *compiled_stage; }
    // The generated main kernel's source (for tests and diagnostics).
    [[nodiscard]] const std::string& kernelSource() const;
    [[nodiscard]] uint64_t scratchBytes() const { return workspace.bytes(); }
    void bindScratchToStream(const Stream& scratch_stream) const override { workspace.bindToStream(scratch_stream); }
    void privatizeScratchForGraphCapture() const override { workspace.privatize("direct_conv1d_backward_graph_capture"); }
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalFlopCount(uint64_t valid_example_count = 0) const noexcept override;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalByteCount(uint64_t valid_example_count = 0) const noexcept override;

   private:
    [[nodiscard]] std::optional<uint64_t> publishedActiveValues(uint64_t valid_example_count) const noexcept;
    void zeroParameterGradients(Stream& run_stream) const;
    void stampUnfold();
    void stampMix();

    std::shared_ptr<const CompiledDirectConv1dBackward> compiled_stage;
    Tensor input;
    Tensor filter;
    Tensor grad_output;
    std::optional<Tensor> bias;
    std::optional<Tensor> offsets;
    std::optional<Tensor> input_grad;
    std::optional<Tensor> filter_grad;
    std::optional<Tensor> bias_grad;
    // dW when only dBias is asked for: the kernel reduces both.
    std::optional<Tensor> filter_grad_unused;
    // A fold's plane gradient when only dBias is asked for: the unfold kernel writes both.
    std::optional<Tensor> input_grad_unused;
    Stream stream;
    std::shared_ptr<RaggedDirectConv1dBackward> ragged_backward;
    std::shared_ptr<DenseDirectConv1dBackward> dense_backward;
    std::shared_ptr<RaggedDirectConv1dUnfold> ragged_unfold;  // a fold's
    std::optional<Tensor> derivative_at;                      // a mixing stage's
    std::shared_ptr<RaggedMixConv1dBackward> mix_backward;    // a mixing stage's
    uint64_t mix_input_channels = 0;                          // a mixing stage's C_in
    mutable StageScratch workspace;
};

}  // namespace ThorImplementation

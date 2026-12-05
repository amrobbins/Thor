#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/StageScratch.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/ConvolutionSpatial.h"
#include "Utilities/Expression/DirectConv1d.h"
#include "Utilities/Expression/DirectConv1dEpilogue.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/TensorOperations/Ragged/RaggedPartitionRequirement.h"

namespace ThorImplementation {

// The output dimensions of a DIRECT_CONV1D node for its input and filter dimensions: dense [N, C_in, W] ->
// [N, C_out, W_out]; ragged [A, C_in] -> [A, C_out]. Throws std::runtime_error when they do not fit its metadata.
[[nodiscard]] std::vector<uint64_t> inferDirectConv1dOutputDims(const ExprNode& node,
                                                                 const std::vector<uint64_t>& input_dims,
                                                                 const std::vector<uint64_t>& filter_dims);

// A DIRECT_CONV1D stage as compiled: what the node fixes. The channel counts and widths of a dense stage come from its
// tensors when it is stamped.
struct CompiledDirectConv1d {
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

    [[nodiscard]] bool ragged() const noexcept { return ragged_offsets_input_slot != UINT32_MAX; }
    [[nodiscard]] bool hasBiasTensor() const noexcept { return std::holds_alternative<DataType>(bias); }
    [[nodiscard]] RaggedPartitionRequirement raggedPartitionRequirement() const noexcept {
        return ragged() ? (RaggedPartitionRequirement::HOST_EXTENT | RaggedPartitionRequirement::DEVICE_OFFSETS)
                        : RaggedPartitionRequirement::NONE;
    }
    // The stage's output dimensions for its input and filter dimensions. A fold does not read filter_dims.
    [[nodiscard]] std::vector<uint64_t> outputDims(const std::vector<uint64_t>& input_dims,
                                                   const std::vector<uint64_t>& filter_dims) const;
    // 2 * (C_in / groups) * R per output element. A fold: its R adds (filter_dims is not read).
    [[nodiscard]] uint64_t flopsPerOutputElement(const std::vector<uint64_t>& filter_dims) const;
};

// From a DIRECT_CONV1D stage's expression (EquationCompiler::buildDirectConv1dStage's layout). Builds the kernel
// epilogue; throws for what the direct kernels do not cover.
[[nodiscard]] std::shared_ptr<CompiledDirectConv1d> compileDirectConv1dStage(const PhysicalExpression& expr);

// A DIRECT_CONV1D stage bound to its tensors. The kernel is generated and compiled here, when the stage is stamped.
// A ragged stage reads the active value count from the host state published on its offsets at each run.
class StampedDirectConv1d {
   public:
    StampedDirectConv1d(std::shared_ptr<const CompiledDirectConv1d> compiled,
                        Tensor input,
                        Tensor filter,  // an uninitialized tensor for a fold
                        std::optional<Tensor> bias,
                        std::optional<Tensor> offsets,
                        Tensor output,
                        const Stream& stream);

    void run() { runOn(stream); }
    void runOn(Stream& run_stream) const;

    [[nodiscard]] uint32_t gpuNum() const { return output.getPlacement().getDeviceNum(); }
    [[nodiscard]] Tensor getOutputTensor() const { return output; }
    // A fold that keeps its pre-activation (compiled().keep_preactivation): z [capacity, C_out] in the output dtype,
    // written by every run with the output. Of it, as of the output, only the active values are written.
    [[nodiscard]] std::optional<Tensor> getPreactivationTensor() const { return preactivation; }
    [[nodiscard]] const CompiledDirectConv1d& compiled() const { return *compiled_stage; }
    // The generated kernel's source (for tests and diagnostics).
    [[nodiscard]] const std::string& kernelSource() const;
    // Ragged stages: from the active values the host state publishes (the first valid_example_count rows when
    // non-zero); std::nullopt for dense stages or before a batch has published its partition.
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalFlopCount(uint64_t valid_example_count = 0) const noexcept;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalByteCount(uint64_t valid_example_count = 0) const noexcept;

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
struct CompiledDirectConv1dBackward {
    // The forward as it ran; its output dtype is dY's. Its epilogue's bias operand is dropped when dBias is not asked
    // for (the kernel then writes none). A fold's input dtype is its planes' gradient's (dY's without that route).
    CompiledDirectConv1d forward;
    bool input_gradient = false;   // a DIRECT_CONV1D_BACKWARD_X route
    bool filter_gradient = false;  // a DIRECT_CONV1D_BACKWARD_FILTER route
    bool bias_gradient = false;    // a DIRECT_CONV1D_BACKWARD_BIAS route
    DataType filter_gradient_dtype = DataType::FP32;
    DataType bias_gradient_dtype = DataType::FP32;
    // A fold's: local input 0 is the fold's kept pre-activation, not its output.
    bool derivative_at_preactivation = false;

    [[nodiscard]] bool ragged() const noexcept { return forward.ragged(); }
    [[nodiscard]] RaggedPartitionRequirement raggedPartitionRequirement() const noexcept {
        return forward.raggedPartitionRequirement();
    }
    [[nodiscard]] uint32_t stageInputCount() const noexcept {
        return (forward.fold ? 2u : 3u) + (forward.hasBiasTensor() ? 1u : 0u) + (ragged() ? 1u : 0u);
    }
    // The local input that is dY.
    [[nodiscard]] uint32_t gradOutputInput() const noexcept { return forward.fold ? 1u : 2u; }
    [[nodiscard]] DataType outputDTypeFor(ExprOp route) const;
    // input_dims: the stage's input dimensions in its input order.
    [[nodiscard]] std::vector<uint64_t> outputDimsFor(ExprOp route, const std::vector<std::vector<uint64_t>>& input_dims) const;
    // dX, dW and recomputing the pre-activation each 2 * (C_in / groups) * R per output element, dBias 1.
    // A fold's: the derivative 1 and dBias 1 (filter_dims is not read); its R stores are no arithmetic.
    [[nodiscard]] uint64_t flopsPerOutputElement(const std::vector<uint64_t>& filter_dims) const;
};

// From a DirectConv1dBackward stage's expression (EquationCompiler::buildDirectConv1dBackwardStage's layout, every
// route of the forward merged in). Throws for what the backward kernels do not cover (ragged: depthwise only; dense grouped with dX: where its shared form exists).
[[nodiscard]] std::shared_ptr<CompiledDirectConv1dBackward> compileDirectConv1dBackwardStage(const PhysicalExpression& expr);

// A DirectConv1dBackward stage bound to its tensors: one launch of the backward kernel (plus its finish when the sums
// need one) writes every gradient asked for. dW and dBias are written, not added to. Its scratch is a private buffer
// until the plan binds it to its stream's shared scratch. An empty ragged batch writes zero dW and dBias.
// A fold's: `input` is what the derivative is taken at (y or z) and `filter` an uninitialized tensor; input_grad is the planes' gradient, of which the active
// values are written and nothing past them.
class StampedDirectConv1dBackward {
   public:
    StampedDirectConv1dBackward(std::shared_ptr<const CompiledDirectConv1dBackward> compiled,
                                Tensor input,
                                Tensor filter,
                                Tensor grad_output,
                                std::optional<Tensor> bias,
                                std::optional<Tensor> offsets,
                                std::optional<Tensor> input_grad,
                                std::optional<Tensor> filter_grad,
                                std::optional<Tensor> bias_grad,
                                const Stream& stream);

    void run() { runOn(stream); }
    void runOn(Stream& run_stream) const;

    [[nodiscard]] uint32_t gpuNum() const { return grad_output.getPlacement().getDeviceNum(); }
    [[nodiscard]] const CompiledDirectConv1dBackward& compiled() const { return *compiled_stage; }
    // The generated main kernel's source (for tests and diagnostics).
    [[nodiscard]] const std::string& kernelSource() const;
    [[nodiscard]] uint64_t scratchBytes() const { return workspace.bytes(); }
    void bindScratchToStream(const Stream& scratch_stream) const { workspace.bindToStream(scratch_stream); }
    void privatizeScratchForGraphCapture() const { workspace.privatize("direct_conv1d_backward_graph_capture"); }
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalFlopCount(uint64_t valid_example_count = 0) const noexcept;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalByteCount(uint64_t valid_example_count = 0) const noexcept;

   private:
    [[nodiscard]] std::optional<uint64_t> publishedActiveValues(uint64_t valid_example_count) const noexcept;
    void zeroParameterGradients(Stream& run_stream) const;
    void stampUnfold();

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
    mutable StageScratch workspace;
};

}  // namespace ThorImplementation

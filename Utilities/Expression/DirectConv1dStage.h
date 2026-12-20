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
#include "Utilities/Expression/RaggedMixConv1dDirect.h"
#include "Utilities/Expression/StageIoDiagnostic.h"
#include "Utilities/Expression/StampedStage.h"
#include "Utilities/TensorOperations/Ragged/RaggedPartitionRequirement.h"

namespace ThorImplementation {

// The output dimensions of a DIRECT_CONV1D node for its input and filter dimensions: ragged [A, C_in] -> [A, C_out];
// dense (channels last, depthwise, where DirectConv1d::denseDepthwiseCovers) [N, W, C] -> [N, W_out, C], with the
// filter [C, kernel_width, 1]. Throws std::runtime_error when they do not fit its metadata.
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

// Which kernels a dense stage is stamped with: the dense channels-last ones (ChannelsLastDirectConv1dForward and
// ChannelsLastDirectConv1dBackward, up to DirectConv1d::kMaxKernelWidth taps, any stride and padding; the backward at a
// stride and a dilation with no common factor) or the ragged kernels on uniform rows (any width, stride 1 with the
// width kept). Where the ragged kernels cannot run a stage (DirectConv1d::denseDepthwiseCovers' second case) it is
// the dense kernels'.
//   MEASURED  the faster where both can, as measured on an RTX 5090.
//             Forward: the dense kernel up to DirectConv1d::kChannelsLastSharedShapeMaxTaps taps (the numbers are
//             beside it), and at every width it has under a dilation.
//             Backward: the dense kernels at every width they have (the numbers are beside
//             DirectConv1d::channelsLastBackwardCovers).
//   DENSE     the dense kernels wherever they can
//   RAGGED    the ragged kernels wherever they can
// For measuring one against the other: THOR_DIRECT_CONV1D_DENSE_FORWARD and THOR_DIRECT_CONV1D_DENSE_BACKWARD, =dense
// or =ragged, in the environment, or what a test set (std::nullopt restores the environment's). Read when a stage is
// stamped.
enum class DenseKernels { MEASURED, DENSE, RAGGED };
[[nodiscard]] DenseKernels denseForwardKernels();
void setDenseForwardKernelsForTests(std::optional<DenseKernels> kernels);
[[nodiscard]] DenseKernels denseBackwardKernels();
void setDenseBackwardKernelsForTests(std::optional<DenseKernels> kernels);
// Whether a dense forward of kernel_width taps is stamped with the dense kernel. ragged_kernels_can: stride 1 and the
// output as wide as the input.
[[nodiscard]] bool denseForwardTakesTheDenseKernel(uint64_t kernel_width, uint64_t dilation, bool ragged_kernels_can);
// The same for a dense backward, which the dense kernels have only where the stride and the dilation share no factor.
[[nodiscard]] bool denseBackwardTakesTheDenseKernel(uint64_t kernel_width, uint64_t stride, uint64_t dilation, bool ragged_kernels_can);

// The share of the blocks the device holds at once that a dense kernel's launch fills
// (ChannelsLastDirectConv1dForward::setResidentGridMultiple and the backward's): std::nullopt leaves the kernel's own
// launch, which for the forward is every block and for the backward the blocks an SM of
// DirectConv1d::channelsLastBackwardBlocksPerSm. A smaller share is fewer and longer lanes: a backward lane starts
// with steps it only takes dZ of and ends with a set of sums in scratch, so fewer lanes read and write less, on fewer
// threads. For measuring that trade (the backward's rule came from it):
// THOR_DIRECT_CONV1D_DENSE_FORWARD_GRID and THOR_DIRECT_CONV1D_DENSE_BACKWARD_GRID in the environment, a number in
// (0, 1024]; anything else there throws std::invalid_argument. Set, the backward fills that share and its own rule
// is off (1: every block, the launch through zip 2069). Read when a stage is stamped.
[[nodiscard]] std::optional<double> parseDenseGridMultiple(const char* text);
[[nodiscard]] std::optional<double> denseForwardGridMultiple();
[[nodiscard]] std::optional<double> denseBackwardGridMultiple();

// The steps a pass of the dense backward takes (DirectConv1d::ChannelsLastBackwardSpec::values_per_pass): std::nullopt
// leaves the kernel's rule (DirectConv1d::preferredValuesPerPass). For measuring another:
// THOR_DIRECT_CONV1D_DENSE_BACKWARD_PASS in the environment, one of 1, 2, 4, 8 and 16; anything else there throws
// std::invalid_argument. Set, every dense backward stamped takes that pass. Read when a stage is stamped.
[[nodiscard]] std::optional<uint32_t> parseDensePassSteps(const char* text);
[[nodiscard]] std::optional<uint32_t> denseBackwardPassSteps();

// THOR_DIRECT_CONV1D_DENSE_LAUNCH_LOG in the environment (anything but empty): a stage stamped on the dense kernels
// prints to stdout, once a process for each distinct line, what its kernel is and the launch it makes of the batch it
// was stamped for: "# conv1d_dense_forward" or "# conv1d_dense_backward", then the shape, the kernel's packet, pass,
// lane slots and registers a thread, the blocks an SM and the SMs the device holds of it, and the launch's lane,
// lanes, blocks and (backward) sets of sums. For reading a measured time against the launch that made it.
[[nodiscard]] bool denseLaunchLog();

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
    // What a stamped stage runs it on is decided when it is stamped (RaggedMixConv1dDirect.h): the N-d family's ragged
    // kernels where they cover its direction, on the same operands, else those GEMMs and folds.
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
    // written by every run with the output where it is stored (storesPreactivation). Of it, as of the output, only the
    // active values are written.
    [[nodiscard]] std::optional<Tensor> getPreactivationTensor() const { return preactivation; }
    // The kept pre-activation is for the stages that read it, and a backward plan linked to this forward's says whether
    // any of its stages does (StampedExecutionPlan::linkDirectConv1dKeptPreactivationsFrom). Where the plans linked so
    // far read none of it (a mixing backward on the kernels that sums Z again, RaggedMixConv1dDirect.h), a mixing
    // stage on the kernels runs the kernels that store y alone: the tensor stays the plan's and is not written.
    // A plan that reads it, linked before or after, has it stored again for good. Not linked, the stage stores it. The
    // GEMMs' fold and a fold stage store it under every link (their backwards read it).
    // The link is also when such a mixing stage's kernels are compiled (prepareKernels): the one kernel it then runs.
    void linkPreactivationReaders(bool read);
    [[nodiscard]] bool storesPreactivation() const { return preactivation.has_value() && !preactivation_unread; }
    // A mixing stage on the kernels that keeps its pre-activation compiles no kernel when it is stamped: the kernels
    // that store the sums and those that store y alone are not the same, and which it runs is its links' to say
    // (RaggedMixConv1dDirect.h). This compiles those of the stage as it stands, where they are not compiled yet: at a
    // link, for a linked plan's stage the link did not reach, and before a stage is captured into a graph. A stage
    // none of these reached compiles them at its first run. Nothing to do for every other stage.
    void prepareKernels() const;
    [[nodiscard]] const CompiledDirectConv1d& compiled() const { return *compiled_stage; }
    // A mixing stage's scratch (on the GEMMs the tap planes of one chunk, the running sum and cuBLASLt's workspace; on
    // the kernels the partial sums of a filter taken in parts, where y is not FP32), or a ragged depthwise stage's past
    // 64 taps (its filter by tap): a private buffer until the plan binds it to its stream's shared scratch. 0 for the
    // other stages.
    [[nodiscard]] uint64_t scratchBytes() const { return workspace.bytes(); }
    void bindScratchToStream(const Stream& scratch_stream) const override { workspace.bindToStream(scratch_stream); }
    // Also the stage's kernels, which a capture must not compile (called outside capture, before it).
    void privatizeScratchForGraphCapture() const override {
        workspace.privatize("direct_conv1d_mix_graph_capture");
        prepareKernels();
    }
    // A mixing stage on the GEMMs: how a batch of active_values values cuts its taps.
    [[nodiscard]] std::optional<RaggedMixConv1dBucket> mixBucketFor(uint64_t active_values) const {
        return mix_forward ? std::optional<RaggedMixConv1dBucket>(mix_forward->bucketFor(active_values)) : std::nullopt;
    }
    // A mixing stage that runs on the N-d family's ragged kernels (RaggedMixConv1dDirect.h).
    [[nodiscard]] bool mixOnDirectKernels() const { return mix_direct_forward != nullptr; }
    // The generated kernel's source (for tests and diagnostics): a mixing stage's on the kernels is of the kernels it
    // runs as it stands (storesPreactivation), which this compiles where they are not yet.
    [[nodiscard]] const std::string& kernelSource() const;
    // Ragged stages: from the active values the host state publishes (the first valid_example_count rows when
    // non-zero); std::nullopt for dense stages or before a batch has published its partition.
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalFlopCount(uint64_t valid_example_count = 0) const noexcept override;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalByteCount(uint64_t valid_example_count = 0) const noexcept override;

    [[nodiscard]] StageIoDiagnostic ioDiagnostic() const override {
        StageIoDiagnostic diagnostic;
        // A mixing stage's says which of its two engines it runs on (RaggedMixConv1dDirect.h).
        diagnostic.detail = mix_direct_forward ? kRaggedMixOnDirectKernels : mix_forward ? kRaggedMixOnGemms : "direct conv1d";
        // On the kernels, which kernel: the one the stage runs as it stands, 0 until it is compiled (prepareKernels).
        if (mix_direct_forward) diagnostic.executable = mix_direct_forward->kernelFunction(storesPreactivation());
        detail::addStageTensor(diagnostic.reads, "input", input);
        detail::addStageTensor(diagnostic.reads, "filter", filter);
        detail::addStageTensor(diagnostic.reads, "bias", bias);
        detail::addStageTensor(diagnostic.reads, "offsets", offsets);
        detail::addStageTensor(diagnostic.writes, "output", output);
        if (storesPreactivation()) detail::addStageTensor(diagnostic.writes, "preactivation", preactivation);
        return diagnostic;
    }

   private:
    [[nodiscard]] std::optional<uint64_t> publishedActiveValues(uint64_t valid_example_count) const noexcept;

    std::shared_ptr<const CompiledDirectConv1d> compiled_stage;
    Tensor input;
    Tensor filter;
    std::optional<Tensor> bias;
    std::optional<Tensor> offsets;
    Tensor output;
    std::optional<Tensor> preactivation;
    bool preactivation_has_reader = false;  // a linked plan reads it
    bool preactivation_unread = false;      // linked, and no linked plan reads it: not stored
    Stream stream;
    // A dense stage's kernel where denseForwardTakesTheDenseKernel().
    std::shared_ptr<ChannelsLastDirectConv1dForward> dense_forward;
    // A ragged depthwise stage's kernel, or a fold's. A dense stage's where dense_forward is not: its [N, W, C] is N
    // uniform rows of W values, with the offsets below.
    std::shared_ptr<RaggedDirectConv1dForward> ragged_forward;
    std::optional<Tensor> uniform_offsets;  // dense on the ragged kernels: 0, W ... N W
    uint64_t uniform_rows = 0;              // dense: N
    uint64_t uniform_values = 0;            // dense: N * W
    // A mixing stage's: one of the two (RaggedMixConv1dDirect.h's rule).
    std::shared_ptr<RaggedMixConv1dForward> mix_forward;
    std::shared_ptr<RaggedMixConv1dDirectForward> mix_direct_forward;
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
// route of the forward merged in). Throws for what the backward kernels do not cover (depthwise only, ragged or dense).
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
    // A mixing stage that runs on the N-d family's ragged kernels (RaggedMixConv1dDirect.h).
    [[nodiscard]] bool mixOnDirectKernels() const { return mix_direct_backward != nullptr; }
    // A mixing stage's: what its epilogue's derivative is taken at (the forward's output or its kept pre-activation),
    // and whether a run reads it. On the kernels it is read where they take the derivative from it as stored, and not
    // where they sum Z again (RaggedMixConv1dDirectBackward::derivativeFromStored); the GEMMs' backward reads it.
    [[nodiscard]] const std::optional<Tensor>& derivativeAt() const { return derivative_at; }
    [[nodiscard]] bool readsDerivativeAt() const {
        return derivative_at.has_value() && (!mix_direct_backward || mix_direct_backward->derivativeFromStored());
    }
    void bindScratchToStream(const Stream& scratch_stream) const override { workspace.bindToStream(scratch_stream); }
    void privatizeScratchForGraphCapture() const override { workspace.privatize("direct_conv1d_backward_graph_capture"); }
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalFlopCount(uint64_t valid_example_count = 0) const noexcept override;
    [[nodiscard]] std::optional<uint64_t> runtimeLogicalByteCount(uint64_t valid_example_count = 0) const noexcept override;

    [[nodiscard]] StageIoDiagnostic ioDiagnostic() const override {
        StageIoDiagnostic diagnostic;
        // A mixing stage's says which of its two engines it runs on (RaggedMixConv1dDirect.h).
        diagnostic.detail = mix_direct_backward ? kRaggedMixOnDirectKernels : mix_backward ? kRaggedMixOnGemms : "direct conv1d backward";
        detail::addStageTensor(diagnostic.reads, "input", input);
        detail::addStageTensor(diagnostic.reads, "filter", filter);
        detail::addStageTensor(diagnostic.reads, "dY", grad_output);
        detail::addStageTensor(diagnostic.reads, "bias", bias);
        detail::addStageTensor(diagnostic.reads, "offsets", offsets);
        if (readsDerivativeAt()) detail::addStageTensor(diagnostic.reads, "derivative_at", derivative_at);
        detail::addStageTensor(diagnostic.writes, "dX", input_grad);
        detail::addStageTensor(diagnostic.writes, "dW", filter_grad);
        detail::addStageTensor(diagnostic.writes, "dB", bias_grad);
        return diagnostic;
    }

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
    // A dense stage's kernels where denseBackwardTakesTheDenseKernel().
    std::shared_ptr<ChannelsLastDirectConv1dBackward> dense_backward;
    // A depthwise stage's kernels, ragged or dense (N uniform rows, as StampedDirectConv1d) where dense_backward is not.
    std::shared_ptr<RaggedDirectConv1dBackward> ragged_backward;
    std::optional<Tensor> uniform_offsets;
    uint64_t uniform_rows = 0;
    uint64_t uniform_values = 0;
    std::shared_ptr<RaggedDirectConv1dUnfold> ragged_unfold;  // a fold's
    std::optional<Tensor> derivative_at;                      // a mixing stage's
    // A mixing stage's: one of the two (RaggedMixConv1dDirect.h's rule).
    std::shared_ptr<RaggedMixConv1dBackward> mix_backward;
    std::shared_ptr<RaggedMixConv1dDirectBackward> mix_direct_backward;
    uint64_t mix_input_channels = 0;                          // a mixing stage's C_in
    mutable StageScratch workspace;
};

}  // namespace ThorImplementation

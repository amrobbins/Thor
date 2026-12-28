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
#include "Utilities/Expression/DirectConv1dEpilogue.h"
#include "Utilities/Expression/DirectConvNd.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/StageIoDiagnostic.h"
#include "Utilities/Expression/StampedStage.h"

// The stages of a DIRECT_CONVND node and of its gradient routes: Thor's direct convolution (depthwise, or groups of up
// to DirectConvNd::kMaxGroupChannels input channels) of rank 1, 2 or 3 on
// dense rows, channels last (DirectConvNd.h), the bias and the epilogue in the kernel. A family beside
// DirectConv1dStage.h's, with what the two share taken from it: the epilogue's JSON and the bias a kernel's epilogue is
// built from (DirectConv1dEpilogue.h).
// Rank 1 (x [N, W, C], filter [K, R, C / groups]: Convolution1d's dense groups of several channels, where
// DirectConv1dStage.h's kernels are depthwise) runs on the kernels of rank 2 as [N, W, 1, C] under [K, R, 1, C / groups],
// which are the same elements: the stage's operands stay rank 1 and only the kernels' spec has the unit axis
// (CompiledDirectConvNd::forwardSpec).

namespace ThorImplementation {

// The dims of a DIRECT_CONVND node's output for these operand dims: x [N, spatial..., C] of rank 1, 2 or 3 (3, 4 or
// 5 dims) and the filter [K, taps..., C / groups] give [N, spatial_out..., K] (depthwise: [C, taps..., 1] and C).
// Throws std::runtime_error where the operands are not those or the node's groups not the filter's, where the node's
// geometry is not positive strides and dilations with non-negative padding (at rank 2, conv_spatial_3d's depth
// entries at their defaults; at rank 1 its height entries too), and where the dilated filter is wider than the
// padded input.
[[nodiscard]] std::vector<uint64_t> inferDirectConvNdOutputDims(const ExprNode& node,
                                                                const std::vector<uint64_t>& input_dims,
                                                                const std::vector<uint64_t>& filter_dims);

// Whether the direct kernels cover this convolution's forward: depthwise or groups of up to
// DirectConvNd::kMaxGroupChannels input channels (a dense convolution of that few among them), rank 1, 2 or 3,
// FP16 / BF16 / FP32 values, and a geometry DirectConvNd::validate takes (the zeros before a row at most the
// filter's reach). input_dims and filter_dims as inferDirectConvNdOutputDims takes them. Does not throw.
[[nodiscard]] bool directConvNdForwardCovers(const std::vector<uint64_t>& input_dims,
                                             const std::vector<uint64_t>& filter_dims,
                                             const ConvolutionSpatial3d& spatial,
                                             uint64_t groups,
                                             DataType input_dtype,
                                             DataType filter_dtype,
                                             DataType output_dtype);

// Whether the direct kernels cover every gradient of a convolution directConvNdForwardCovers takes, with this epilogue
// (its derivative decides what a thread of the gradient kernel holds): dZ with dW and dBias by the gradient kernel, in
// one walk or several (DirectConvNd::gradientParts: the filters no one thread holds, 11 x 11 and 5 x 5 x 5, are taken a
// run of the taps of one axis at a time, Z for dZ and then the sums), and dX by the forward kernels of
// DirectConvNd::inputGradientSpecs, each one kernel or its parts. False where the forward is not covered, for a
// strided filter with a class of taps no thread holds (21 x 21 at stride 2: its dX is one kernel a class), and for
// groups whose dX has no kernel (more than DirectConvNd::kMaxGroupChannels outputs a group: a stem). Without
// input_gradient, whether they cover the parameters' gradients alone, which is what the backward of a layer has whose
// input wants none (a network's first): dX's limits are then not the layer's. Does not throw.
[[nodiscard]] bool directConvNdBackwardCovers(const std::vector<uint64_t>& input_dims,
                                              const std::vector<uint64_t>& filter_dims,
                                              const ConvolutionSpatial3d& spatial,
                                              uint64_t groups,
                                              DataType input_dtype,
                                              DataType filter_dtype,
                                              DataType output_dtype,
                                              const DirectConvNd::Epilogue& epilogue,
                                              bool input_gradient = true);

// Whether the backward of a DIRECT_CONVND takes its epilogue's derivative at the forward's result, for AutoDiff, which
// then gives every route of the convolution that result (BackwardGraphBuilder::directConvNdBackward): by
// DirectConvNd::derivativeFromResultByRule on the gradient kernel's spec for the routes asked for (the stage's own),
// so where the epilogue's result gives its derivative, dW or dBias is asked for, and at the pre-activation the
// gradient would be more than one kernel (9 x 9 and larger, dilated and 5 x 5 x 5 filters with ReLU). Elsewhere the
// routes recompute the pre-activation, or read the sums the forward kept (directConvNdBackwardReadsKeptSums). Does not
// throw.
[[nodiscard]] bool directConvNdBackwardReadsResult(const ExprNode& forward_conv,
                                                   const std::vector<uint64_t>& input_dims,
                                                   const std::vector<uint64_t>& filter_dims,
                                                   DataType input_dtype,
                                                   DataType filter_dtype,
                                                   const DirectConv1dBias& bias,
                                                   bool input_gradient,
                                                   bool filter_gradient,
                                                   bool bias_gradient);

// Whether the backward of a DIRECT_CONVND takes its epilogue's derivative at the sums its forward kept, the
// pre-activation as the forward's kernel stored it beside its output (DirectConvNd::ForwardSpec::kept_sums), for
// AutoDiff, which then asks the forward for them (a Preactivation requirement on the convolution's node) and gives
// every route of the convolution that value (their beta, with ExprNode::direct_conv1d_fold_preactivation). The same
// rule as the result's, for the epilogues whose result does not give their derivative (GELU, Swish, ...): dW or dBias is
// asked for and at the pre-activation the gradient would be more than one kernel
// (DirectConvNd::derivativeFromResultByRule on the epilogue of DirectConvNd::derivativeAtTheKeptSums), so that the
// backward sums no Z again. Measured before it (zip 2319's run, RTX 5090; plans/Thor_Convolution_Performance_Log114):
// dense Conv1d at 7 taps and 16 a group, the backward with Swish 950 us in FP32 and 682 in BF16 where ReLU's, which
// reads the result, took 622 and 459, and the ragged rows' that read their kept sums 591 against 590.
// And the kept sums keep the precision Z is summed from (DirectConvNd::keptSumsAreRead on the output's dtype against
// x's and the filter's), and the convolution's own stage runs (not one whose value is computed another way, its
// beta: a layer on cuDNN's forward with these kernels' backward recomputes Z as before).
// False wherever the result is read. Elsewhere the routes recompute the pre-activation and nothing of the forward's is
// retained. Does not throw.
[[nodiscard]] bool directConvNdBackwardReadsKeptSums(const ExprNode& forward_conv,
                                                     const std::vector<uint64_t>& input_dims,
                                                     const std::vector<uint64_t>& filter_dims,
                                                     DataType input_dtype,
                                                     DataType filter_dtype,
                                                     const DirectConv1dBias& bias,
                                                     bool input_gradient,
                                                     bool filter_gradient,
                                                     bool bias_gradient);

// Whether the direct kernels cover a layer: a convolution whose forward and every gradient they cover
// (directConvNdForwardCovers, directConvNdBackwardCovers), with x, the filter, the bias (where has_bias) and y all in
// dtype, and an epilogue that is an expression of the convolution's value alone (kDirectConv1dEpilogueInput; pointwise,
// as directConv1dEpilogueJson takes it). input_dims: [spatial..., C] of one example (the batch is not a limit of the
// kernels). Without input_gradient: of the gradients the parameters' alone. False, without a throw, where any of that is
// not so.
[[nodiscard]] bool directConvNdLayerCovers(const std::vector<uint64_t>& input_dims,
                                           const std::vector<uint64_t>& filter_taps,
                                           const ConvolutionSpatial3d& spatial,
                                           uint64_t groups,
                                           uint64_t output_channels,
                                           DataType dtype,
                                           bool has_bias,
                                           const Expression& epilogue,
                                           bool input_gradient = true);

// What a Convolution2d or Convolution3d layer that directConvNdLayerCovers runs on, and a dense Convolution1d layer
// that is not DirectConv1d's (input_dims [W, C]: every one of those is timed, a depthwise one too):
//   RULE    a depthwise layer the direct kernels; groups of several channels whichever of the two is the faster when
//           the layer is placed, timed there a direction (ConvNdLayerContest.h; the owner's decisions,
//           plans/Thor_Convolution_Performance_Log80 and Log83): against the library the kernels' step runs from 0.05
//           to 2.3 of its by the channels a group, the dtype and the stride, and the forward alone from 0.05 to 3.2,
//           so no fixed choice is right (log 81), and a training layer may run cuDNN's forward with the kernels'
//           backward.
//   DIRECT  the direct kernels, whatever the groups.
//   CUDNN   the library's convolution with the bias and the activation after it, as every other layer.
//   MIXED   a training layer cuDNN's forward and the direct kernels' backward; an inference layer cuDNN.
// The last three are for measuring one against another (benchmarks/ConvolutionProductionBenchmark.cpp):
// THOR_DIRECT_CONVND_LAYERS=rule, =direct, =cudnn or =mixed in the environment, or what a test or the benchmark set
// (std::nullopt restores the environment's). Anything else in the variable throws std::invalid_argument. Read when a
// layer decides, which is when it is stamped.
enum class ConvNdLayerKernels { RULE, DIRECT, CUDNN, MIXED };
[[nodiscard]] ConvNdLayerKernels parseConvNdLayerKernels(const char* text);  // null or empty: RULE
[[nodiscard]] ConvNdLayerKernels convNdLayerKernels();
void setConvNdLayerKernelsForTests(std::optional<ConvNdLayerKernels> kernels);
// The layers' kernels for a test's scope, the environment's after it: a test of one engine's plan or values pins it,
// since by the rule which engine a layer that is not depthwise runs on is a timing's answer.
class ScopedConvNdLayerKernelsForTests {
   public:
    explicit ScopedConvNdLayerKernelsForTests(ConvNdLayerKernels kernels) { setConvNdLayerKernelsForTests(kernels); }
    ~ScopedConvNdLayerKernelsForTests() { setConvNdLayerKernelsForTests(std::nullopt); }
    ScopedConvNdLayerKernelsForTests(const ScopedConvNdLayerKernelsForTests&) = delete;
    ScopedConvNdLayerKernelsForTests& operator=(const ScopedConvNdLayerKernelsForTests&) = delete;
};

// What a layer runs on (directConvNdLayerCovers' arguments), by convNdLayerKernels: the library's convolution, the
// direct kernels, the faster of the two a direction by a contest when it is placed (covered, not depthwise, by the
// rule), or cuDNN's forward with the kernels' backward by setting (covered). Without input_gradient: of a layer whose
// input wants no gradient, which they cover where they have its forward and its parameters' gradients (a stem of three
// channels to 64 among them, whose dX no kernel computes); by the rule those are the contest's, depthwise ones too.
enum class ConvNdLayerChoice { CUDNN, DIRECT, CONTEST, MIXED };
[[nodiscard]] ConvNdLayerChoice directConvNdLayerChoice(const std::vector<uint64_t>& input_dims,
                                                        const std::vector<uint64_t>& filter_taps,
                                                        const ConvolutionSpatial3d& spatial,
                                                        uint64_t groups,
                                                        uint64_t output_channels,
                                                        DataType dtype,
                                                        bool has_bias,
                                                        const Expression& epilogue,
                                                        bool input_gradient = true);

// A DIRECT_CONVND node, compiled: its dtypes, its geometry and its kernel's epilogue. The kernel itself is compiled
// when the stage is stamped, for the operands' dims.
struct CompiledDirectConvNd : public CompiledStagePayload {
    DataType input_dtype = DataType::FP32;
    DataType filter_dtype = DataType::FP32;
    DataType output_dtype = DataType::FP32;
    DirectConv1dBias bias = 0.0;  // a tensor's dtype (stage input 2), or a constant
    ConvolutionSpatial3d spatial{};
    std::string epilogue_json;
    DirectConvNd::Epilogue epilogue;  // the kernel's, from epilogue_json and the bias
    // The forward was compiled to retain its pre-activation (ExprNode::direct_conv1d_fold_preactivation): the kernel
    // that stores y also stores every output's sum as it is, before the bias and the epilogue, in the output's dtype,
    // to a tensor the stamped stage owns (not a stage output). preactivation_node is the node of the forward
    // expression the plan hands that tensor out for. One more store an output, in a training forward whose backward
    // reads it (directConvNdBackwardReadsKeptSums); every other forward is the kernel without it.
    bool keep_preactivation = false;
    uint32_t preactivation_node = UINT32_MAX;

    [[nodiscard]] bool hasBiasTensor() const noexcept { return std::holds_alternative<DataType>(bias); }
    [[nodiscard]] std::vector<uint64_t> outputDims(const std::vector<uint64_t>& input_dims, const std::vector<uint64_t>& filter_dims) const;
    // The kernel's spec for these operand dims (outputDims' throws), without the kept sums: the stamped stage adds
    // those to its own forward's (keep_preactivation), and a gradient's forward keeps none.
    [[nodiscard]] DirectConvNd::ForwardSpec forwardSpec(const std::vector<uint64_t>& input_dims, const std::vector<uint64_t>& filter_dims) const;
    // A multiply and an add a tap.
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
    // Opts in with DirectConvNdForward::fusable: the forwards of one kernel that keep no pre-activation.
    [[nodiscard]] StageFusion stageFusion(const CompiledExecutionStage& stage,
                                          const std::vector<StageFusionTensor>& inputs,
                                          const std::vector<StageFusionTensor>& outputs) const override;
};

// expr: a stage's expression whose output node is a DIRECT_CONVND over local INPUT nodes (x, the filter, and the bias
// where it is a tensor; a constant bias is a local SCALAR_FP). Throws std::runtime_error where it is not, and where a
// dtype is not FP16, BF16 or FP32.
[[nodiscard]] std::shared_ptr<CompiledDirectConvNd> compileDirectConvNdStage(const PhysicalExpression& expr);

// A DIRECT_CONVND stage bound to its tensors. One launch, or for a filter no one thread holds (11 x 11, 5 x 5 x 5) a
// launch for each part of it (DirectConvNd::forwardParts), on one stream: their sums between them are in y where it is
// FP32, else in the stage's scratch, a float for every element of y (a private buffer until the plan binds it to its
// stream's shared scratch). Where the compiled stage keeps its pre-activation, the launch that stores y stores it too,
// in a tensor of y's dtype and dims that the stage allocates and every run writes.
class StampedDirectConvNd final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::DirectConvNd;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }

    // Compiles the kernel for the tensors' dims on output's device. bias: the bias tensor where the compiled stage
    // has one. Throws as DirectConvNdForward does (std::invalid_argument for a geometry it does not cover).
    StampedDirectConvNd(std::shared_ptr<const CompiledDirectConvNd> compiled,
                        Tensor input,
                        Tensor filter,
                        std::optional<Tensor> bias,
                        Tensor output,
                        const Stream& stream);

    void run() { runOn(stream); }
    void runOn(Stream& run_stream) const override;

    [[nodiscard]] uint32_t gpuNum() const override { return output.getPlacement().getDeviceNum(); }
    [[nodiscard]] Tensor getOutputTensor() const { return output; }
    // The pre-activation the forward keeps for its backward (CompiledDirectConvNd::keep_preactivation), else none.
    [[nodiscard]] std::optional<Tensor> getPreactivationTensor() const { return preactivation; }
    [[nodiscard]] const CompiledDirectConvNd& compiled() const { return *compiled_stage; }
    [[nodiscard]] const DirectConvNdForward& kernel() const { return *forward; }
    [[nodiscard]] uint64_t scratchBytes() const { return workspace.bytes(); }
    void bindScratchToStream(const Stream& scratch_stream) const override { workspace.bindToStream(scratch_stream); }
    void privatizeScratchForGraphCapture() const override { workspace.privatize("direct_convnd_forward_graph_capture"); }

    [[nodiscard]] StageIoDiagnostic ioDiagnostic() const override {
        StageIoDiagnostic diagnostic;
        diagnostic.detail = "direct convnd";
        detail::addStageTensor(diagnostic.reads, "input", input);
        detail::addStageTensor(diagnostic.reads, "filter", filter);
        detail::addStageTensor(diagnostic.reads, "bias", bias);
        detail::addStageTensor(diagnostic.writes, "output", output);
        detail::addStageTensor(diagnostic.writes, "preactivation", preactivation);
        return diagnostic;
    }

   private:
    std::shared_ptr<const CompiledDirectConvNd> compiled_stage;
    Tensor input;
    Tensor filter;
    std::optional<Tensor> bias;
    Tensor output;
    std::optional<Tensor> preactivation;  // the kept sums, where the compiled stage keeps them
    Stream stream;
    std::shared_ptr<DirectConvNdForward> forward;
    // The scratch: the parts' sums (FP32), where the forward is in parts and y is not FP32; else none.
    uint64_t partial_elements = 0;
    mutable StageScratch workspace;
};

// The DIRECT_CONVND_BACKWARD_* routes of one forward convolution, run by one stage. Local inputs: x (0), the filter (1),
// dY (2), and the bias when it is a tensor (3).
struct CompiledDirectConvNdBackward : public CompiledStagePayload {
    // The forward as it ran; its output dtype is dY's. Its epilogue's bias operand is dropped when dBias is not asked
    // for (the gradient kernel then reduces none).
    CompiledDirectConvNd forward;
    bool input_gradient = false;   // a DIRECT_CONVND_BACKWARD_X route
    bool filter_gradient = false;  // a DIRECT_CONVND_BACKWARD_FILTER route
    bool bias_gradient = false;    // a DIRECT_CONVND_BACKWARD_BIAS route
    DataType filter_gradient_dtype = DataType::FP32;
    DataType bias_gradient_dtype = DataType::FP32;
    // The routes have a value the forward stored (their beta_node), the stage's last input: the gradient kernel takes
    // the epilogue's derivative there and sums no pre-activation (DirectConvNd::GradientSpec::derivative_from_result).
    // It is the forward's result, or with at_kept_sums the sums the forward kept
    // (ExprNode::direct_conv1d_fold_preactivation on the routes), where the derivative is the epilogue's own
    // (DirectConvNd::derivativeAtTheKeptSums); in dY's dtype and dims either way.
    bool reads_result = false;
    bool at_kept_sums = false;

    [[nodiscard]] uint32_t stageInputCount() const noexcept { return 3u + (forward.hasBiasTensor() ? 1u : 0u) + (reads_result ? 1u : 0u); }
    // Whether the epilogue has a derivative: dZ is then dY times it, at a pre-activation recomputed from x, or at the
    // forward's stored value with reads_result (its result, or its kept sums); without one dZ is dY.
    [[nodiscard]] bool hasDerivative() const noexcept { return !forward.epilogue.derivative.empty(); }
    [[nodiscard]] DataType outputDTypeFor(ExprOp route) const;
    // input_dims: the stage's input dimensions in its input order.
    [[nodiscard]] std::vector<uint64_t> outputDimsFor(ExprOp route, const std::vector<std::vector<uint64_t>>& input_dims) const;
    // dX, the sums of dW and dBias, and recomputing the pre-activation (not with reads_result) each the forward's per
    // output element; dBias 1.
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
    // dX's kernel, where that is one and dZ is dY (no derivative): a forward kernel on the filter reversed, fused as a
    // forward is. The gradients of the filter and the bias stay the stage's.
    [[nodiscard]] StageFusion stageFusion(const CompiledExecutionStage& stage,
                                          const std::vector<StageFusionTensor>& inputs,
                                          const std::vector<StageFusionTensor>& outputs) const override;
    [[nodiscard]] std::optional<size_t> onlyFusedOutput(const CompiledExecutionStage& stage) const override;
};

// From a DirectConvNdBackward stage's expression (buildDirectConvNdBackwardStage's layout, every route of the forward
// merged in). Throws std::runtime_error where it is not that, where routes of different convolutions are in it, where
// dX is not in x's dtype, and where a dtype is not FP16, BF16 or FP32.
[[nodiscard]] std::shared_ptr<CompiledDirectConvNdBackward> compileDirectConvNdBackwardStage(const PhysicalExpression& expr);

// A DirectConvNdBackward stage bound to its tensors. Its launches, in order, on one stream:
//   - the gradient kernel (DirectConvNdGradient: one walk, or several where no one thread holds the filter with its
//     sums and a derivative) where dW or dBias is asked for or the epilogue has a derivative: dZ where dX reads it, and
//     the sums; then the finish of the sums, which writes dW and dBias (written, not added to); a finish after every
//     kernel of the sums where they are several;
//   - dX's kernels (DirectConvNdInputGradient) on dZ, or on dY where the epilogue has no derivative.
// dZ, the sums, and the partial sums of a filter taken in parts (Z's for dZ, dX's) are in the stage's scratch: a private
// buffer until the plan binds it to its stream's shared scratch.
// Every batch item is run.
class StampedDirectConvNdBackward final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::DirectConvNdBackward;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }

    // Compiles the kernels for the tensors' dims on dY's device. Throws std::runtime_error where the tensors are not
    // the compiled stage's, and as the kernels do (std::invalid_argument for a convolution they do not cover:
    // directConvNdBackwardCovers).
    StampedDirectConvNdBackward(std::shared_ptr<const CompiledDirectConvNdBackward> compiled,
                                Tensor input,
                                Tensor filter,
                                Tensor grad_output,
                                std::optional<Tensor> bias,
                                std::optional<Tensor> input_grad,
                                std::optional<Tensor> filter_grad,
                                std::optional<Tensor> bias_grad,
                                const Stream& stream,
                                std::optional<Tensor> result = std::nullopt);  // the forward's stored value: with reads_result

    void run() { runOn(stream); }
    void runOn(Stream& run_stream) const override { launchOn(run_stream, true); }
    // Without dX's kernels.
    void runRestOn(Stream& run_stream) const override { launchOn(run_stream, false); }

    [[nodiscard]] uint32_t gpuNum() const override { return grad_output.getPlacement().getDeviceNum(); }
    [[nodiscard]] const CompiledDirectConvNdBackward& compiled() const { return *compiled_stage; }
    // The gradient kernel; null where dX of a convolution without a derivative is all that is asked for.
    [[nodiscard]] const DirectConvNdGradient* gradientKernel() const { return gradient.get(); }
    // dX's kernels; null without dX.
    [[nodiscard]] const DirectConvNdInputGradient* inputGradientKernels() const { return input_gradient.get(); }
    // Whether dZ is stored (in the scratch): the gradient kernel's storesDz.
    [[nodiscard]] bool storesDz() const { return dz_bytes != 0; }
    [[nodiscard]] uint64_t scratchBytes() const { return workspace.bytes(); }
    void bindScratchToStream(const Stream& scratch_stream) const override { workspace.bindToStream(scratch_stream); }
    void privatizeScratchForGraphCapture() const override { workspace.privatize("direct_convnd_backward_graph_capture"); }

    [[nodiscard]] StageIoDiagnostic ioDiagnostic() const override {
        StageIoDiagnostic diagnostic;
        diagnostic.detail = "direct convnd backward";
        detail::addStageTensor(diagnostic.reads, "input", input);
        detail::addStageTensor(diagnostic.reads, "filter", filter);
        detail::addStageTensor(diagnostic.reads, "dY", grad_output);
        detail::addStageTensor(diagnostic.reads, "bias", bias);
        detail::addStageTensor(diagnostic.reads, "result", result);
        detail::addStageTensor(diagnostic.writes, "dX", input_grad);
        detail::addStageTensor(diagnostic.writes, "dW", filter_grad);
        detail::addStageTensor(diagnostic.writes, "dB", bias_grad);
        return diagnostic;
    }

   private:
    void launchOn(Stream& run_stream, bool with_input_gradient) const;

    std::shared_ptr<const CompiledDirectConvNdBackward> compiled_stage;
    Tensor input;
    Tensor filter;
    Tensor grad_output;
    std::optional<Tensor> bias;
    std::optional<Tensor> result;  // the forward's result or its kept sums, where the compiled stage reads one
    std::optional<Tensor> input_grad;
    std::optional<Tensor> filter_grad;
    std::optional<Tensor> bias_grad;
    // dW when only dBias is asked for: the finish writes both.
    std::optional<Tensor> filter_grad_unused;
    Stream stream;
    std::shared_ptr<DirectConvNdGradient> gradient;
    std::shared_ptr<DirectConvNdInputGradient> input_gradient;
    // The scratch: FP32 elements at its start, which the launches use one after another (Z's partial sums, the sets of
    // the sums, dX's partial sums: the most any of them needs); then dZ (dY's dtype and dims) at dz_offset, which is 0
    // without those and otherwise past them and a tensor's end padding, on a tensor's alignment.
    uint64_t float_elements = 0;
    uint64_t dz_offset = 0;
    uint64_t dz_bytes = 0;
    mutable StageScratch workspace;
};

}  // namespace ThorImplementation

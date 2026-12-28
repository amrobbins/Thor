#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/ExecutionDiagnostics.h"
#include "Utilities/Expression/StageFusion.h"

namespace ThorImplementation {

struct CompiledExecutionStage;

// The kinds of stamped stage. Each has one stamped class, which returns it from kind().
enum class StampedStageKind {
    FusedKernel,
    CudaKernel,
    Reduction,
    ArgMinMax,
    SegmentedReduction,
    SegmentedBroadcast,
    Scan,
    Softmax,
    SanitizePackedTail,
    RmsNorm,
    LayerNorm,
    LayerNormBackward,
    RmsNormBackward,
    EmbeddingLookup,
    Matmul,
    DependencyBarrier,
    InPlaceRope,
    Attention,
    AttentionBackward,
    Convolution,
    ConvolutionBackward,
    ReduceMinMaxBackward,
    ScanMinMaxBackward,
    Conditional,
    DenseCopy,
    BatchedDot,
    DirectConv1d,
    DirectConv1dBackward,
    TakeAlongAxisBackward,
    Pooling,
    Upsampling,
    DirectConvNd,
    DirectConvNdBackward,
    Fp8BlockStore,
    Fp8Convolution,
    Einsum,
    EinsumBackward,
    Fp16TensorStore
};

[[nodiscard]] inline std::string stampedStageKindName(const StampedStageKind kind) {
    switch (kind) {
        case StampedStageKind::FusedKernel:
            return "FusedKernel";
        case StampedStageKind::CudaKernel:
            return "CudaKernel";
        case StampedStageKind::Reduction:
            return "Reduction";
        case StampedStageKind::ArgMinMax:
            return "ArgMinMax";
        case StampedStageKind::SegmentedReduction:
            return "SegmentedReduction";
        case StampedStageKind::SegmentedBroadcast:
            return "SegmentedBroadcast";
        case StampedStageKind::Scan:
            return "Scan";
        case StampedStageKind::Softmax:
            return "Softmax";
        case StampedStageKind::SanitizePackedTail:
            return "SanitizePackedTail";
        case StampedStageKind::RmsNorm:
            return "RmsNorm";
        case StampedStageKind::LayerNorm:
            return "LayerNorm";
        case StampedStageKind::LayerNormBackward:
            return "LayerNormBackward";
        case StampedStageKind::RmsNormBackward:
            return "RmsNormBackward";
        case StampedStageKind::EmbeddingLookup:
            return "EmbeddingLookup";
        case StampedStageKind::Matmul:
            return "Matmul";
        case StampedStageKind::DependencyBarrier:
            return "DependencyBarrier";
        case StampedStageKind::InPlaceRope:
            return "InPlaceRope";
        case StampedStageKind::Attention:
            return "Attention";
        case StampedStageKind::AttentionBackward:
            return "AttentionBackward";
        case StampedStageKind::Convolution:
            return "Convolution";
        case StampedStageKind::ConvolutionBackward:
            return "ConvolutionBackward";
        case StampedStageKind::ReduceMinMaxBackward:
            return "ReduceMinMaxBackward";
        case StampedStageKind::ScanMinMaxBackward:
            return "ScanMinMaxBackward";
        case StampedStageKind::Conditional:
            return "Conditional";
        case StampedStageKind::DenseCopy:
            return "DenseCopy";
        case StampedStageKind::BatchedDot:
            return "BatchedDot";
        case StampedStageKind::DirectConv1d:
            return "DirectConv1d";
        case StampedStageKind::DirectConv1dBackward:
            return "DirectConv1dBackward";
        case StampedStageKind::DirectConvNd:
            return "DirectConvNd";
        case StampedStageKind::DirectConvNdBackward:
            return "DirectConvNdBackward";
        case StampedStageKind::TakeAlongAxisBackward:
            return "TakeAlongAxisBackward";
        case StampedStageKind::Pooling:
            return "Pooling";
        case StampedStageKind::Upsampling:
            return "Upsampling";
        case StampedStageKind::Fp8BlockStore:
            return "Fp8BlockStore";
        case StampedStageKind::Fp16TensorStore:
            return "Fp16TensorStore";
        case StampedStageKind::Fp8Convolution:
            return "Fp8Convolution";
        case StampedStageKind::Einsum:
            return "Einsum";
        case StampedStageKind::EinsumBackward:
            return "EinsumBackward";
    }
    return "<unknown>";
}

// What an execution plan asks of every stamped stage. A stamped class derives from this, names its kind with
// kStageKind and kind(), and overrides what applies to it; the defaults are what a stage that has none of it does.
// StampedExecutionStage holds one, and StampedExecutionStage::stageAs<T>() reaches the class behind it.
class StampedStage {
   public:
    virtual ~StampedStage() = default;

    [[nodiscard]] virtual StampedStageKind kind() const = 0;
    [[nodiscard]] std::string kindName() const { return stampedStageKindName(kind()); }
    [[nodiscard]] virtual uint32_t gpuNum() const = 0;

    virtual void runOn(Stream& run_stream) const = 0;
    // A stage that takes no runtime scalars ignores them. This has a name of its own, not a second runOn: a stage that
    // overrides one of two virtual overloads hides the other from its own type (nvcc's warning #611).
    virtual void runOnWithRuntimeScalars(Stream& run_stream, const std::unordered_map<std::string, float>& runtime_scalars) const {
        (void)runtime_scalars;
        runOn(run_stream);
    }
    // Of a stage that gives a fused kernel one of its outputs (CompiledStagePayload::onlyFusedOutput): everything runOn
    // does but the launch that writes that output.
    virtual void runRestOn(Stream& run_stream) const {
        (void)run_stream;
        throw std::logic_error(kindName() + ": the stage does not run in part.");
    }
    // Tensors its kernel reads that are none of the stage's inputs (the statistics a LayerNorm's backward has of its
    // forward), as they are now: a fused kernel reads them too, and stageFusion has them after the inputs.
    [[nodiscard]] virtual std::vector<Tensor> alsoReads() const { return {}; }
    // Tensors its kernel writes that are none of the stage's outputs (the statistics a LayerNorm keeps for its backward),
    // as they are now: a fused kernel writes them too, and stageFusion has them after the outputs. Any that only a fused kernel
    // needs is made when it is first asked for, and freed by releaseFusionMemory.
    [[nodiscard]] virtual std::vector<Tensor> alsoWrites() const { return {}; }
    // The stage is not fused after all: what alsoWrites made for it is not needed.
    virtual void releaseFusionMemory() const {}
    // CompiledStagePayload::stageFusion of the stage it is stamped from, or, of a kernel whose form is chosen for the device,
    // the stamped stage's own.
    [[nodiscard]] virtual StageFusion stageFusion(const CompiledExecutionStage& stage,
                                                  const std::vector<StageFusionTensor>& inputs,
                                                  const std::vector<StageFusionTensor>& outputs) const;
    // In place of runOn, each time a fused kernel does all of the stage's work: what runOn notes on the host.
    virtual void ranFused() const {}
    // The runtime scalars the stage reads (empty when it reads none).
    [[nodiscard]] virtual std::unordered_set<std::string> runtimeScalarNames() const { return {}; }

    // The count StampedExecutionStage::flopCount() reports in place of the stage's fixed count, once the batch has
    // published what it needs (std::nullopt until then, and for stages without one).
    [[nodiscard]] virtual std::optional<uint64_t> runtimeFlopCount() const { return std::nullopt; }
    // The logical counts for the batch's active work: the first valid_example_count rows when non-zero. std::nullopt
    // before a batch has published its partition, and for stages without one.
    [[nodiscard]] virtual std::optional<uint64_t> runtimeLogicalFlopCount(uint64_t valid_example_count = 0) const {
        (void)valid_example_count;
        return std::nullopt;
    }
    [[nodiscard]] virtual std::optional<uint64_t> runtimeLogicalByteCount(uint64_t valid_example_count = 0) const noexcept {
        (void)valid_example_count;
        return std::nullopt;
    }

    // Thor gives operation-local cuDNN Frontend convolution plans stamping-stream affinity so plan/workspace/autotuning
    // state remains within one execution domain. This is Thor's ownership/scheduling policy, not a claim that cuDNN
    // plans are intrinsically bound to the handle used while constructing them.
    [[nodiscard]] virtual bool requiresStampedStream() const { return false; }

    // A stage that uses a stream's shared scratch reads its address at each launch. A CUDA graph would freeze that
    // address, and the graph may run apart from the stream's other lessees, so such a stage gets a private buffer
    // before capture. Must be called outside capture: it may allocate.
    virtual void privatizeScratchForGraphCapture() const {}
    // Swap the stage's private workspace for a lease on scratch_stream's shared scratch. Only for a stage that the plan
    // runs on scratch_stream (lane 0).
    virtual void bindScratchToStream(const Stream& scratch_stream) const { (void)scratch_stream; }

    // What the stage runs, and every tensor it reads or writes that is not its own scratch. More than a diagnostic: a
    // network fuses kernels across a tensor, and then may leave it unwritten, by whether a stage reads it
    // (StampedExecutionPlan::stageReads, NetworkKernelFusion). A read left out is a read of memory nothing wrote.
    [[nodiscard]] virtual StageIoDiagnostic ioDiagnostic() const = 0;

    // The debug build's per-kind execution counter (expressionTestExecutionCounters) this stage counts in, if any.
    [[nodiscard]] virtual std::optional<detail::ExpressionPhysicalExecutionKind> testExecutionCounterKind() const {
        return std::nullopt;
    }
    // Whether its fused kernels write none of its outputs, only alsoWrites's: runRestOn, which finishes them, writes those
    // (CompiledStagePayload::restFinishesFused).
    [[nodiscard]] virtual bool restWritesOutputs() const { return false; }

   protected:
    StampedStage() = default;
    StampedStage(const StampedStage&) = default;
    StampedStage(StampedStage&&) = default;
    StampedStage& operator=(const StampedStage&) = default;
    StampedStage& operator=(StampedStage&&) = default;
};

// A stage that only orders others: the scheduler waits on its prerequisites before reaching it and records a
// completion event only when a later stage consumes it. It does no CUDA work.
class StampedDependencyBarrier final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::DependencyBarrier;

    explicit StampedDependencyBarrier(uint32_t gpu_num) : gpu_num(gpu_num) {}

    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }
    [[nodiscard]] uint32_t gpuNum() const override { return gpu_num; }
    void runOn(Stream& run_stream) const override { (void)run_stream; }
    [[nodiscard]] StageIoDiagnostic ioDiagnostic() const override { return {}; }

   private:
    uint32_t gpu_num;
};

}  // namespace ThorImplementation

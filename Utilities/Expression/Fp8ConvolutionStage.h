#pragma once

// A CONV2D, CONV2D_BACKWARD_DATA or CONV2D_BACKWARD_FILTER stage that may run block-scaled FP8 (ExprNode::conv_fp8,
// Expression::conv2d's recipe): stamped on Thor's FP8 GEMMs (Fp8Convolution.h) where those cover it and are the faster of
// the two there, on cuDNN otherwise (ConvolutionStage.cpp).
//
// Which is faster is timed when a stage is stamped, a pass at a time: the forward, the input gradient and the filter
// gradient each have their own answer. Then, where a convolution's two gradients are stamped one after the other and both
// may run FP8, the two as one pass (Fp8ConvolutionPass::GRADIENTS, dY quantized once) are timed against cuDNN's two, and
// replace the separate stages where they beat cuDNN's and the best of the separate ones. On an RTX 5090 a ResNet's 3x3
// (BF16, a batch of 64, warm) takes 0.53, 0.64 and 0.87 of cuDNN's time a step at 7x7x512, 14x14x256 and 28x28x128, and 2.3
// of it at 56x56x64, whose planes are nine copies of a large x (Log 221). A strided convolution's forward and filter
// gradient are such passes too; its input gradient is not, and neither are its two gradients as one.
//
// The contest is the layers' (ConvNdLayerContest.h, runTimedContest): the stage's two engines on operands of their own in
// a few slots; before each sample the cache is emptied, and then the operand that the layer before or after has just
// written (x for the forward, dY for the gradients) is written in every slot. The result is kept for the process by the
// pass's shapes, dtypes and GPU. A tie is FP8's.

#include "Utilities/Expression/ExecutionDiagnostics.h"
#include "Utilities/Expression/Fp8Convolution.h"
#include "Utilities/Expression/StageIoDiagnostic.h"
#include "Utilities/Expression/StampedStage.h"
#include "Utilities/Common/StageScratch.h"

#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ThorImplementation {

// What such a stage runs: the faster (the default), FP8 wherever it covers the pass, or cuDNN. For measuring and for
// tests: THOR_FP8_CONVOLUTIONS=timed, =fp8 or =cudnn in the environment, or what a test or a benchmark set.
enum class Fp8ConvolutionEngines { TIMED, FP8, CUDNN };
[[nodiscard]] Fp8ConvolutionEngines parseFp8ConvolutionEngines(const char* text);
[[nodiscard]] Fp8ConvolutionEngines fp8ConvolutionEngines();
void setFp8ConvolutionEnginesForTests(std::optional<Fp8ConvolutionEngines> engines);

class ScopedFp8ConvolutionEnginesForTests {
   public:
    explicit ScopedFp8ConvolutionEnginesForTests(Fp8ConvolutionEngines engines) { setFp8ConvolutionEnginesForTests(engines); }
    ~ScopedFp8ConvolutionEnginesForTests() { setFp8ConvolutionEnginesForTests(std::nullopt); }
    ScopedFp8ConvolutionEnginesForTests(const ScopedFp8ConvolutionEnginesForTests&) = delete;
    ScopedFp8ConvolutionEnginesForTests& operator=(const ScopedFp8ConvolutionEnginesForTests&) = delete;
};

struct Fp8ConvolutionContestResult {
    std::string key;
    bool fp8 = false;  // the faster
    // Microseconds a run; infinity for an engine that did not run, and then why.
    double fp8_us = std::numeric_limits<double>::infinity();
    double cudnn_us = std::numeric_limits<double>::infinity();
    std::string fp8_failure;
    std::string cudnn_failure;
    uint32_t slots = 0;
    bool cached = false;  // from an earlier contest of this process
};
[[nodiscard]] uint64_t fp8ConvolutionContestsTimed();
[[nodiscard]] std::optional<Fp8ConvolutionContestResult> lastFp8ConvolutionContest();
[[nodiscard]] std::vector<Fp8ConvolutionContestResult> keptFp8ConvolutionContests();  // by key
void clearFp8ConvolutionContestsForTests();

class StampedFp8Convolution final : public StampedStage {
   public:
    static constexpr StampedStageKind kStageKind = StampedStageKind::Fp8Convolution;
    [[nodiscard]] StampedStageKind kind() const override { return kStageKind; }
    [[nodiscard]] std::optional<detail::ExpressionPhysicalExecutionKind> testExecutionCounterKind() const override {
        return detail::ExpressionPhysicalExecutionKind::Convolution;
    }
    // Its scratch is leased from the stream it was stamped on.
    [[nodiscard]] bool requiresStampedStream() const override { return true; }

    void run() { runOn(stream); }
    void runOn(Stream& run_stream) const override;
    void privatizeScratchForGraphCapture() const override;

    // From here on the filter is quantized at the next run only, and at the run after each filterChanged(): for a forward
    // whose filter does not change between runs (CustomLayer::keepFp8ConvolutionFilters, an inference-only layer's). It
    // takes a buffer of the filter's size in FP8. Nothing for a stage captured into a CUDA graph, or that reads no filter.
    void keepFilter() const;
    void filterChanged() const { kept_filter_is_current = false; }
    [[nodiscard]] bool keepsFilter() const { return kept_filter.has_value(); }
    [[nodiscard]] const Tensor& filterTensor() const { return tensors.filter; }

    [[nodiscard]] uint32_t gpuNum() const override { return tensors.y.getPlacement().getDeviceNum(); }
    [[nodiscard]] const Fp8ConvolutionSpec& spec() const { return convolution->spec(); }
    [[nodiscard]] StageIoDiagnostic ioDiagnostic() const override;

    StampedFp8Convolution(std::shared_ptr<const Fp8Convolution> convolution, Fp8ConvolutionTensors tensors, const Stream& stream);

   private:
    const std::shared_ptr<const Fp8Convolution> convolution;
    const Fp8ConvolutionTensors tensors;
    mutable Stream stream;
    const StageScratch scratch;
    mutable std::optional<Tensor> kept_filter;
    mutable bool kept_filter_is_current = false;
};

// cuDNN's run of the same pass on the tensors given, stamped on the contest's stream.
using Fp8ConvolutionRival = std::function<std::function<void()>(Fp8ConvolutionTensors& tensors)>;

// The pass's FP8 stage where fp8ConvolutionEngines and the contest have it run so; nullptr: it is cuDNN's. rival_key:
// what cuDNN's time depends on beside the spec.
[[nodiscard]] std::shared_ptr<StampedFp8Convolution> stampFp8Convolution(const Fp8ConvolutionSpec& spec,
                                                                         const Fp8ConvolutionTensors& tensors,
                                                                         const Stream& stream,
                                                                         const std::string& rival_key,
                                                                         const Fp8ConvolutionRival& rival);

// Whether the two gradients as one FP8 pass are the thing to run: faster than cuDNN's two (both), and than the best the
// two do apart, each on its own faster engine.
[[nodiscard]] bool fp8GradientsWin(const Fp8ConvolutionContestResult& both, const Fp8ConvolutionContestResult& input_gradient,
                                   const Fp8ConvolutionContestResult& filter_gradient);
// Both gradients as one stage, where that is what should run; nullptr: the two stay as they were stamped (by
// stampFp8Convolution, each of them, before this). tensors: all five. rival: cuDNN's two passes, dX then dW.
[[nodiscard]] std::shared_ptr<StampedFp8Convolution> stampFp8Gradients(const Fp8ConvolutionSpec& input_gradient,
                                                                       const Fp8ConvolutionSpec& filter_gradient,
                                                                       const Fp8ConvolutionTensors& tensors,
                                                                       const Stream& stream,
                                                                       const std::string& rival_key,
                                                                       const Fp8ConvolutionRival& rival);

}  // namespace ThorImplementation

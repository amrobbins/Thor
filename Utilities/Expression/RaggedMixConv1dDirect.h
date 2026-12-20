#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/DirectConvNd.h"
#include "Utilities/Expression/RaggedMixConv1d.h"

// A ragged channel-mixing convolution (RaggedMixConv1d.h's: RaggedExpression::mixConv1d, the mixing node's stage) on
// the N-d family's ragged kernels (DirectConvNdSource.h, "Ragged rows") in place of the GEMMs and folds. The operands
// are the GEMM engine's, the filter in its layout [C_in, R * m] and dW in it, so a stage runs either on the same
// tensors and a layer's weights do not depend on which.
//
// The rule (the owner's decision of 18 Dec, plans/Thor_Convolution_Performance_Log97: a rule, no contest, nothing more
// to stamp): a stage's direction runs on the kernels wherever they take it. A stage on the kernels stamps no row
// bucket's GEMMs. Measured as layers, each on the kernels and on the GEMMs (RTX 5090, zip 2259's run,
// plans/Thor_Convolution_Performance_Log98; 512 channels at 4, 8 and 16 a group, 3, 7, 15 and 31 taps and 3 at
// dilation 8, BF16 and FP32, full rows, rows of 1 to W and of 1 to W / 4: 60 pairs), the GEMMs' time over the
// kernels':
//   the forward           3.6 to 47 on full rows, 1.2 to 36 and 1.04 to 10.5: the kernels' in every pair
//   the backward          2.3 to 33, 1.2 to 71 and 0.70 to 10.0: the GEMMs' in 4 pairs, 16 a group in BF16 on the
//                         short rows (0.97, 0.78, 0.83 and 0.70 at 3, 7, 15 and 31 taps)
//   a training step       2.8 to 35, 1.2 to 61 and 0.84 to 10.1: the GEMMs' in 3 (0.86, 0.94 and 0.84 at 7, 15 and 31)
// The ratio does not fall with the taps (a step on full rows in BF16 at 3, 7, 15 and 31 taps: 2.8, 2.8, 3.6 and 3.1
// at 16 a group; 10, 25, 32 and 33 at 4), so the rule has no bound on the filter (patch 2257's stopped at 7 taps of 16
// a group, the widest then measured). Placing a layer for inference and training takes the GEMMs' time to a
// thirteenth of it on the kernels, and a backward's host time is 4 to 41 us where the GEMMs' is 10 us to 13 ms.
//
// The kernels do not take, and the GEMMs run under every setting:
//   - more than DirectConvNd::kMaxGroupChannels channels a group either way, and whatever else
//     DirectConvNd::validate refuses or has no kernel for;
//   - a backward without x (a stage of dX alone: a frozen filter's; the kernels walk x);
//   - a backward without the filter (a stage of dW alone: a first layer's) whose derivative no kernel takes from a
//     stored value (below).
// Where a forward is on the kernels and its backward on the GEMMs, or the other way round, each reads only what the
// other writes: y, and the pre-activation where the plan keeps one.
//
// The derivative is the stage's, by the epilogue's kind and not by its name, of what the stage gives beside dY:
//   - the forward's result (DirectConv1d::DerivativeFrom::RESULT; max(z, 0) takes 0 at z == 0);
//   - the pre-activation (DerivativeFrom::PREACTIVATION: an epilogue whose result does not give its derivative,
//     GELU, Swish, Mish, softplus and whatever else is written as such an expression). The plan has the training
//     forward keep the sums before the bias, and the kernels' forward stores them beside y as the GEMM engine's fold
//     does (DirectConvNd::ForwardSpec::kept_sums: one more store an output), so the plan's contract does not depend on
//     the engine.
// The kernels read that value as it is stored (the same kernels for either: DirectConvNd::derivativeAtTheKeptSums)
//   - where their rule says a stored value is read (DirectConvNd::derivativeFromResultByRule: a gradient that is
//     several kernels at Z), and
//   - where the stage does not hold the filter, whatever the rule (a kernel that sums Z reads the filter);
// the kept sums only where their dtype, the output's, keeps the precision of x and the filter (the owner's rule of
// 19 Dec for a stored value against a recompute: with a narrower output Z is summed again, and a stage without the
// filter is the GEMMs'). Else the kernels sum Z again from x and the filter and take the same derivative there (the
// result's by DirectConvNd::derivativeAtZAsTheResults).
// Measured with Z summed again for every filter (RTX 5090, zip 2300's run,
// plans/Thor_Convolution_Performance_Log103; 512 channels, full rows, us), GELU's and Swish's backward against
// ReLU's:
//   3 taps at 4 and 8 a group, one kernel at Z for all three   BF16 124 and 130 for 123, 155 and 166 for 150;
//                                                              FP32 230 and 232 for 230, 226 and 225 for 226
//   7 taps at 16 a group, where ReLU's reads its result        BF16 708 and 781 for 547; FP32 941 and 939 for 630
// With the kept sums read (zip 2304's run, plans/Thor_Convolution_Performance_Log104; the same rows): at 7 taps of
// 16 a group GELU's and Swish's backward 547 and 567 us in BF16 for ReLU's 545, 632 and 619 in FP32 for 627. A
// first layer's step (dW alone), the GEMMs' over the kernels': 2.6 to 9.4 on full rows for Swish and 3.4 to 11.5 for
// ReLU, 0.86 to 3.0 and 1.01 to 3.6 on short rows (the one behind: Swish at 7 taps of 16 a group in BF16).
// To zip 2300 the kernels did not read the kept sums, and a backward without the filter was the GEMMs'. To zip 2295 a
// stage with such an epilogue trained on the GEMMs both ways, a step 0.89 to 10.7 of ReLU's on the kernels
// (plans/Thor_Convolution_Performance_Log100 and 101).
//
// Where no stage reads the kept sums (the kernels' backward that sums Z again, with x and the filter held: one gradient
// kernel at Z) the forward does not store them: a training pair's plans are linked
// (StampedExecutionPlan::linkDirectConv1dKeptPreactivationsFrom), the backward stage says whether it reads what its
// derivative is taken at, and the forward's stage then runs the kernel that stores y alone. The store is one more
// tensor of the output's size at the memory rate: 55 to 59 us on a 95 us forward at 3 taps in FP32 on full rows, 15% of
// a step, read by nothing to zip 2304. Without it (zip 2308's run, plans/Thor_Convolution_Performance_Log105) GELU's
// and Swish's training forward is their inference forward and a FP32 step ReLU's (322 to 328 us for 381 to 385). The
// tensor stays the plan's: its memory is not given back.
//
// Which kernel such a forward runs is settled before it is compiled. Zips 2310 to 2314 had one kernel for both: it kept
// the sums only at a launch given a tensor for them. That kernel is not the inference kernel even at a launch without
// one (zip 2313's two runs and their listings, plans/Thor_Convolution_Performance_Log108 and 109; BF16, 3 taps, full
// rows): at 8 a group it holds 83 registers for 78, past where an SM holds 24 blocks of it, to 20, and Swish's forward
// is 66 us for 57.5; at 4 a group, at the same blocks and four instructions more a step, the compiler orders the step
// otherwise (Swish's loads are issued 22 and 49 instructions ahead of their first use for 62 and 104) and the forward
// is 65.7 us for 52.2 to 54.6 (GELU's 62.7 for 55.2). So a forward that keeps its pre-activation compiles nothing when
// it is built: at its first link it compiles the kernel that stores y alone where no plan reads the sums (the inference
// kernel's source, one module with it) and the one that keeps them where one does, and one kernel either way. Not
// linked, it compiles the keeping kernel at its first run. The keeping kernel stores the sums at every launch. To zip
// 2308 the stage compiled it when it was built and a second kernel without the store at the link, 46 to 75 ms more at a
// layer's placement.

namespace ThorImplementation {

// RULE: as above. GEMM: the GEMMs and folds, whatever the kernels take, for measuring one engine against the other
// and for the tests of the GEMM engine: THOR_RAGGED_MIX_KERNELS=rule or =gemm in the environment, or what a test or a
// benchmark set (std::nullopt restores the environment's). Anything else in the variable throws
// std::invalid_argument. Read when a stage is stamped.
enum class RaggedMixKernels { RULE, GEMM };
[[nodiscard]] RaggedMixKernels parseRaggedMixKernels(const char* text);  // null or empty: RULE
[[nodiscard]] RaggedMixKernels raggedMixKernels();
void setRaggedMixKernelsForTests(std::optional<RaggedMixKernels> kernels);
class ScopedRaggedMixKernelsForTests {
   public:
    explicit ScopedRaggedMixKernelsForTests(RaggedMixKernels kernels) { setRaggedMixKernelsForTests(kernels); }
    ~ScopedRaggedMixKernelsForTests() { setRaggedMixKernelsForTests(std::nullopt); }
    ScopedRaggedMixKernelsForTests(const ScopedRaggedMixKernelsForTests&) = delete;
    ScopedRaggedMixKernelsForTests& operator=(const ScopedRaggedMixKernelsForTests&) = delete;
};

// What a stage on the kernels says of itself in its StageIoDiagnostic::detail (benchmarks read the engine off it).
inline constexpr const char* kRaggedMixOnDirectKernels = "mixing convolution on the N-d ragged kernels";
inline constexpr const char* kRaggedMixOnGemms = "mixing convolution on the GEMMs and folds";

// The N-d kernels' spec of a mixing convolution: a sequence on packed ragged rows with the filter in the GEMM's
// layout. plane_cap_bytes, chunk_taps, gemm_compute_dtype and the tail settings are the GEMM engine's and are not
// read. Throws std::invalid_argument for groups that do not divide the channels.
[[nodiscard]] DirectConvNd::ForwardSpec raggedMixConv1dDirectSpec(const RaggedMixConv1dSpec& spec);

// Whether a stage of this convolution runs its forward on the kernels: raggedMixKernels is not the GEMMs', and the
// kernels take it (they and their layouts exist), keeping the pre-activation or not. Does not throw.
[[nodiscard]] bool raggedMixConv1dForwardOnDirectKernels(const RaggedMixConv1dSpec& spec, bool keep_preactivation);
// The same for the gradients asked for, from dY and the forward's result or its kept pre-activation
// (gradients.derivative_from): the gradient kernel (dZ, dW in the filter's layout and dtype, dBias) and the gradient
// of x's kernels. filter_held: whether the backward is given the filter (a stage holds it where it holds dX); without
// it the kernels are those that read none. A backward on the kernels is given x. Does not throw.
[[nodiscard]] bool raggedMixConv1dBackwardOnDirectKernels(const RaggedMixConv1dSpec& spec,
                                                          const RaggedMixConv1dBackward::Gradients& gradients,
                                                          bool filter_held);
// Whether such a backward on the kernels takes the derivative from what it is given as stored (the result, or the kept
// sums) and sums no Z; false for one that is not the kernels'. What RaggedMixConv1dDirectBackward::derivativeFromStored
// says of the object, without a device. Does not throw.
[[nodiscard]] bool raggedMixConv1dBackwardReadsTheStoredValue(const RaggedMixConv1dSpec& spec,
                                                              const RaggedMixConv1dBackward::Gradients& gradients,
                                                              bool filter_held);

class RaggedMixConv1dDirectForward {
   public:
    // The forward on device_num. keep_preactivation: it can also store the sums before the bias, in y's dtype. Without
    // it the kernel (or, for a filter no one thread holds, its parts') is compiled here. With it nothing is: the
    // kernels of a run that stores the sums and of one that stores y alone differ (the last part's), and which the
    // forward runs is its plans' to say (prepare; the header's account). Throws as DirectConvNdForward does for a
    // convolution it does not cover (raggedMixConv1dForwardOnDirectKernels).
    RaggedMixConv1dDirectForward(const RaggedMixConv1dSpec& spec, bool keep_preactivation, int device_num);

    // Compiles the kernels of a run that stores the pre-activation (stores_preactivation; only where the forward was
    // built to keep it) or of one that stores y alone, where they are not compiled yet. A stage calls it when its
    // plans are linked, so that no kernel is compiled at a run. Throws as the constructor does.
    void prepare(bool stores_preactivation) const;
    // Whether those kernels are compiled, and the loaded function of the one that stores y (0 where they are not):
    // diagnostics. Neither compiles.
    [[nodiscard]] bool prepared(bool stores_preactivation) const;
    [[nodiscard]] uintptr_t kernelFunction(bool stores_preactivation) const;

    // RaggedMixConv1dForward::run's operands: y for the first active_values values, which the first num_rows rows of
    // offsets partition; of y only those are written, and x is not written.
    //   preactivation   [capacity, C_out] of y's dtype, only where the forward was built to keep it: its active
    //                   values are written with y's. Null for a run that stores y alone
    //   scratch         a UINT8 tensor of at least scratchBytes() bytes, 256-byte aligned, where that is not 0; else
    //                   unread
    // The kernels of either run are compiled here where prepare has not (the first such run).
    void run(const Tensor& x,
             const Tensor& offsets,
             const Tensor& filter,
             const std::vector<Tensor>& channel_operands,
             Tensor& y,
             Tensor* preactivation,
             const Tensor* scratch,
             uint64_t active_values,
             uint64_t num_rows,
             Stream& stream) const;

    // The partial sums of a forward in parts whose y is not FP32, a float for every element of y at capacity; else 0.
    // The same for both runs.
    [[nodiscard]] uint64_t scratchBytes() const { return partial_elements_ * sizeof(float); }
    // The kernels of a run that stores the pre-activation, or of one that stores y alone (the last part's source for
    // a filter in parts): compiled here where they are not yet.
    [[nodiscard]] const DirectConvNdForward& kernel(bool stores_preactivation) const;
    [[nodiscard]] const std::string& kernelSource(bool stores_preactivation) const { return kernel(stores_preactivation).source(); }

   private:
    RaggedMixConv1dSpec spec_;
    int device_num_ = 0;
    uint64_t partial_elements_ = 0;
    bool keeps_preactivation_ = false;
    // One of each at most, compiled once (prepare, or the first run that needs it).
    mutable std::once_flag plain_once_, keeping_once_;
    mutable std::unique_ptr<DirectConvNdForward> plain_;    // stores y alone
    mutable std::unique_ptr<DirectConvNdForward> keeping_;  // stores the sums beside y
    mutable std::atomic<bool> plain_ready_{false}, keeping_ready_{false};
};

class RaggedMixConv1dDirectBackward {
   public:
    // Compiles the kernels of the gradients asked for on device_num; filter_held as
    // raggedMixConv1dBackwardOnDirectKernels'. Throws as the kernels do for what they do not cover.
    RaggedMixConv1dDirectBackward(const RaggedMixConv1dSpec& spec,
                                  const RaggedMixConv1dBackward::Gradients& gradients,
                                  bool filter_held,
                                  int device_num);

    // RaggedMixConv1dBackward::run's operands. The launches, in order: the gradient kernel with its finish (dZ where
    // dX reads it, dW and dBias, written, not added to), then the gradient of x's kernels on dZ, or on dY where the
    // epilogue has no derivative. Of dX only the active values are written (the GEMM engine also zeroes the rest of
    // its bucket's rows). active_values is not 0.
    //   derivative_at   what the stage takes the derivative at, [capacity, C_out] of the output's dtype: the forward's
    //                   output (DerivativeFrom::RESULT) or its kept pre-activation (PREACTIVATION). Read where the
    //                   derivative is taken from it as stored (derivativeFromStored); else not read: Z is summed
    //                   again from x and the filter, and the derivative is the same one there (0 at a tie of
    //                   max(z, 0) either way)
    //   filter          not read where the object was built without it
    //   scratch         a UINT8 tensor of at least scratchBytes() bytes, 256-byte aligned
    void run(const Tensor& derivative_at,
             const Tensor& dy,
             const Tensor& x,
             const Tensor& offsets,
             const Tensor& filter,
             const std::vector<Tensor>& channel_operands,
             Tensor* dx,
             Tensor* dw,
             Tensor* dbias,
             const Tensor* scratch,
             uint64_t active_values,
             uint64_t num_rows,
             Stream& stream) const;

    // FP32 elements at its start, which the launches use one after another (the sets of the sums, the partial sums of
    // a filter taken in parts), then dZ [capacity, C_out] on a tensor's alignment where it is stored.
    [[nodiscard]] uint64_t scratchBytes() const { return dz_bytes_ != 0 ? dz_offset_ + dz_bytes_ : float_elements_ * sizeof(float); }
    // Whether a run writes dBias: asked for, and the epilogue has a bias operand.
    [[nodiscard]] bool biasGradient() const { return bias_gradient_; }
    [[nodiscard]] bool derivativeFromStored() const { return from_stored_; }
    // The gradient kernel; null where dX of a convolution without a derivative is all that is asked for.
    [[nodiscard]] const DirectConvNdGradient* gradientKernel() const { return gradient_.get(); }
    [[nodiscard]] const DirectConvNdInputGradient* inputGradientKernels() const { return input_gradient_.get(); }
    // For tests and diagnostics: the gradient kernel's source, or the gradient of x's last kernel's without one.
    [[nodiscard]] const std::string& kernelSource() const;

   private:
    DataType output_dtype_ = DataType::FP32;
    uint64_t capacity_ = 0;
    uint64_t output_channels_ = 0;
    bool bias_gradient_ = false;
    bool from_stored_ = false;
    std::unique_ptr<DirectConvNdGradient> gradient_;
    std::unique_ptr<DirectConvNdInputGradient> input_gradient_;
    // dW where dBias is asked for without it: the finish writes both.
    std::optional<Tensor> filter_gradient_unused_;
    uint64_t float_elements_ = 0;
    uint64_t dz_offset_ = 0;
    uint64_t dz_bytes_ = 0;
};

}  // namespace ThorImplementation

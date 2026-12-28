#pragma once

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/Expression.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

// The contest of a Convolution2d or Convolution3d layer's two engines when the layer is placed, and of a dense
// Convolution1d layer's that is not the 1-d direct kernels' (DIRECT_CONVND at rank 1): Thor's direct kernels
// (DIRECT_CONVND: one stage a direction) against cuDNN's convolution with the bias and the activation after it. A layer
// the direct kernels cover that is not depthwise runs each direction on whichever is the faster on its own operands
// (ConvNdLayerChoice::CONTEST, DirectConvNdStage.h): by the channels a group, the dtype and the stride either is the
// faster (the kernels by up to 21 times, cuDNN by up to 3), and the two directions do not always agree. At 16 channels
// a group and a stride in BF16, cuDNN's forward takes 0.34 of the kernels' and its backward 1.7 times theirs: neither
// engine alone is within a fifth of the two together (plans/Thor_Convolution_Performance_Log83).
//
// What is timed: each engine's forward and, for a training layer, each engine's backward (the gradients of every
// input: x, the filter, the bias), each by itself. Each engine's plans are stamped on operands of the layer's shapes
// and dtypes and run in the timed contest the cuDNN convolutions choose their plans with (runTimedContest,
// Utilities/Common/CudnnFrontendPlanContest.h), once a direction: a warm-up, a screening that drops an engine more than
// twice the other's time after one execution, ten timed rounds in rotated order, the mean without the fastest and
// the slowest sample. An engine whose plans do not stamp or run is out, with its reason kept; with both out the
// contest throws.
//
// What the layer then runs:
//   an inference layer   the faster forward.
//   a training layer     the least forward + backward of three: the direct kernels both ways; cuDNN both ways; cuDNN's
//                        forward with the direct kernels' backward (Expression::directConv2d's `forward`: the kernels'
//                        backward reads x, the filter, the bias, dY and at most the layer's output, whichever engine
//                        wrote it).
// A layer whose input wants no gradient (a network's first) has none in its backward, and none in the contest's
// (input_gradient): cuDNN's backward is then its filter gradient alone, and the direct kernels' stores no dZ for a dX.
// The kernels cover more of those layers than of the others, since a dX of more than 16 outputs a group has no kernel:
// the 3x3 of 3 to 64 channels a U-Net begins with trains in 279 us on them where cuDNN's gradient takes 564 (BF16,
// plans/Thor_Convolution_Performance_Log290).
// Not the kernels' forward with cuDNN's backward: cuDNN's backward reads the convolution before its bias and
// activation, which the kernels' forward does not write (its one launch writes the activation's value), and no layer
// measured is the faster that way. A tie is the direct kernels': both ways, then their backward alone.
//
// cuDNN's forward is timed as the network will run it: where a network that fuses kernels is being placed, its convolution and
// the kernel behind it (the bias, the activation) are one graph of cuDNN's if that is the faster
// (StampedExecutionPlan::fusionWithConvolution). Through patch 2601 the contest timed the two apart, for the network fuses them
// later: the sums were written and read back in its times and not in the layer's, and Conformer's first layer ran the kernels'
// forward, 392 us where cuDNN's took 331 (plans/Thor_Convolution_Performance_Log293).
//
// Every run finds what a layer in a network finds (the owner's decision, 18 Dec 2026): its upstream operand written
// just before it, everything else it reads cold. In each sample, and in one taken again, the contest copies the
// device's L2 in bytes from one buffer onto another (twice the L2 moved, so nothing a run reads is in the cache), then
// writes the direction's upstream operand in every slot with a kernel of the operand's size: x before the forwards, as
// the layer before this one has just written it; dY before the backwards, as the layer after it has. The operand is
// then in the cache as far as it fits, and the runs follow a kernel of a layer's size and not an idle device. Both
// matter: with x in the cache the direct kernels' BF16 forward is 18 to 59 us under its cold time and cuDNN's 0 to 16
// (the kernels are bound by memory), and a run after an idle device or a copy reads the kernels 2 to 12 us over a run
// after another plan's kernels, which is what a network gives it (plans/Thor_Convolution_Performance_Log88, Log89).
// A sample's executions are each on an operand slot of their own; the copy and the writes run between the sample's
// hold and its executions (runTimedContest's prepare). A network's first layer does not have its input written just
// before; the contest does not know a layer's place and times it as any other.
// A training contest's backward plans write their gradients into tensors given to them, as a layer's write into the
// network's: a plan no stage of which can write a gradient's tensor copies it there after its stages (cuDNN's at
// rank 1, whose dX is a reshape of the convolution's: Log89), and the contest times that copy with it.
// A backward is timed without its forward before it, so it does not find
// its x and y in the cache, as a layer's does not (the rest of the network ran in between); the values it reads are
// what its own forward left when the plans were run once, before any is timed. The slots: x (and dY) of the layer's
// size, a stamped plan a slot an engine; one for a large layer, up to eight where the layer is small and a sample
// several executions.
// (Through patch 2216 the operands were cold by rotation alone, in up to 12 slots: small layers were timed warm, a
// backward right after its forward found x and y warm, and a slot's stamps made a placement take up to 11 s. Through
// patch 2220 a training layer was timed as its forward and backward together and ran one engine both ways. Through
// patch 2230 the cache was emptied by a write of twice the L2, before the hold: every line a run evicted was one to
// write back, and the run followed the hold's idle stream. A run timed so reads the direct kernels 6 to 21 us above
// the layer benchmark's rotation and cuDNN's BF16 forward 2 to 5 above it, with a copy in place of the write 4 to 14
// and 0 to 2: plans/Thor_Convolution_Performance_Log87. The order of the hold and the emptying then made no
// difference measured; what a run by itself has over a rotation's is that its own kernels did not run just before
// it: Log88.)
//
// The result is kept for the process by what it depends on: the device, inference or training, the convolution (groups,
// strides, dilations, padding, the epilogue), the operands' dims and dtypes, and the caller's configuration (what else
// its expressions differ by). A second layer of the same key is not timed.

namespace ThorImplementation {

enum class ConvNdLayerEngine { DIRECT, CUDNN };

// How one engine was timed in one direction, for the layer benchmark and for reading a contest against it.
struct ConvNdLayerContestTiming {
    std::vector<double> samples_us;   // the samples in the order taken, microseconds an execution (a screened-out engine: one)
    double host_us = std::numeric_limits<double>::infinity();  // the host's queueing of an execution: the samples' median
    uint32_t launches_per_sample = 0;
    uint32_t retaken_samples = 0;     // samples taken again: the host's queueing outlasted the hold
    std::string stages;               // the stage kinds of the engine's plan in the direction, '|' between them
    bool one_graph = false;           // a forward's convolution and the kernel behind it ran as one graph of cuDNN's
};

struct ConvNdLayerContestResult {
    // What the layer runs: its forward's engine and, of a training layer, its backward's (an inference layer's
    // backward is its forward's: nothing runs it). Never the direct kernels' forward with cuDNN's backward.
    ConvNdLayerEngine forward = ConvNdLayerEngine::CUDNN;
    ConvNdLayerEngine backward = ConvNdLayerEngine::CUDNN;
    bool training = false;
    // Microseconds a run of each engine's forward and, in a training contest, of its backward (infinity in an
    // inference contest). An engine screened out of a direction keeps its one sample; one that failed is infinity
    // both ways, with why.
    double direct_forward_us = std::numeric_limits<double>::infinity();
    double cudnn_forward_us = std::numeric_limits<double>::infinity();
    double direct_backward_us = std::numeric_limits<double>::infinity();
    double cudnn_backward_us = std::numeric_limits<double>::infinity();
    std::string direct_failure;
    std::string cudnn_failure;
    // Each engine's samples a direction (the backward's empty in an inference contest).
    ConvNdLayerContestTiming direct_forward_timing, cudnn_forward_timing, direct_backward_timing, cudnn_backward_timing;
    uint32_t slots = 0;   // the operand slots the plans rotated through
    // The slots each engine was stamped on: all of them, or one where the screen took it out first
    // (convNdLayerContestScreens below), and none where it did not stamp.
    uint32_t direct_slots = 0, cudnn_slots = 0;
    bool cached = false;  // from an earlier contest of the same key
    std::string key;
};

// direct and cudnn: the layer's two expressions of the same inputs and one output, output_name; direct has one
// DIRECT_CONVND node, or none: a contest also times two forms of the library's convolution against each other
// (Convolution3d: cuDNN's forward first, and that forward as a backward-data pass, convForwardAsBackwardData below). The
// two may read different inputs, each stamped on those of the inputs its expression reads; the result's "direct" is
// then the first form and its "cudnn" the second, a tie the first's, and what convolution it is, is in the caller's
// configuration; `parameters` then names every input other than x that either form reads. In a training contest each
// form is a whole, its forward with its own backward (the result's forward and backward are one engine), and an input
// the layer makes itself (internal by its name, "__...") is read and not differentiated.
// inputs: the layer's tensors by the expressions' input names, all of them differentiated in a
// training contest; rotating_input names x among them. Both engines run on tensors of the contest's own, of random
// values; of `inputs` only an index that the layer made is read. parameters: the others, each once, in the order the
// layer differentiates them after x (a CustomLayer's: its parameters in their own order, the filter and then the bias). A training contest's backward is the gradient of
// x and then theirs in that order, so its plans' stages are in the layer's order. (Through patch 2234 the order was
// the inputs map's: cuDNN's backward ran its bias reduction before its two convolutions, where the layer's runs it
// after them, and the contest read it 2 to 7 % under the layer's plan at rank 1 in BF16 and 2 to 7 % over it at
// rank 2: plans/Thor_Convolution_Performance_Log88.) input_gradient: whether the layer's backward has x's; an inference
// contest does not read it. forms_mix: of two forms, that a training layer may also run the second's forward with the first's
// backward (which reads nothing that only its own forward writes); the result then has the second's engine forward and the
// first's backward. Runs on stream, and synchronizes it. Throws
// std::invalid_argument for operands that are not those, and std::runtime_error where neither engine runs.
[[nodiscard]] ConvNdLayerContestResult convNdLayerContest(const PhysicalOutputs& direct,
                                                          const PhysicalOutputs& cudnn,
                                                          const std::unordered_map<std::string, Tensor>& inputs,
                                                          const std::string& rotating_input,
                                                          const std::vector<std::string>& parameters,
                                                          const std::string& output_name,
                                                          const std::string& configuration,
                                                          bool training,
                                                          bool input_gradient,
                                                          Stream& stream,
                                                          bool forms_mix = false);

// A grouped Convolution3d layer that the direct kernels do not run, at stride 1 with as many zeros behind an
// axis as before it: its forward as cuDNN's forward, or as the backward-data pass of the convolution the other way round
// (ForwardAsBackwardDataFilter.h: the same values; cuDNN's engines for the two differ, and for a 3-d ResNeXt's third
// stage the second takes 0.13 of the first's time, plans/Thor_Convolution_Performance_Log238).
//   RULE    whichever is the faster when the layer is placed, timed there by convNdLayerContest.
//   ALWAYS  the backward-data pass, wherever the layer could take it.
//   NEVER   cuDNN's forward, as before patch 2474.
// A training layer takes it too (patch 2484): its forward's value from the backward-data pass, its gradients the
// convolution's own as before (Expression::conv3d's `forward`), the two forms timed forward and backward together.
// The last two are for measuring one against the other and for tests: THOR_CONV_FORWARD_AS_BACKWARD_DATA=rule, =always
// or =never in the environment, or what a test set (std::nullopt restores the environment's). Anything else in the
// variable throws std::invalid_argument. Read when a layer decides, which is when it is stamped.
enum class ConvForwardAsBackwardData { RULE, ALWAYS, NEVER };
[[nodiscard]] ConvForwardAsBackwardData parseConvForwardAsBackwardData(const char* text);  // null or empty: RULE
[[nodiscard]] ConvForwardAsBackwardData convForwardAsBackwardData();
void setConvForwardAsBackwardDataForTests(std::optional<ConvForwardAsBackwardData> setting);

// A transposed convolution (ConvolutionTransposeNd) of one group whose filter is its stride along every axis, without padding: a
// decoder's 2x2 at stride 2. No two of its windows overlap, so each input position gives a block of the output: a GEMM of the
// input [positions, C] and the filter, [C, taps * K] as it is stored, and a permutation that puts the blocks in the output's order,
// in one kernel with the bias and the activation. cuDNN has few engines for a backward-data pass at a stride, and writes the
// output before the bias reads it: a 3-d U-Net's 64 to 32 channels at 128^3 took 969 us where the bytes take 219 (BF16,
// plans/Thor_Convolution_Performance_Log288). The gradients are GEMMs too, behind the permutation the other way; cuDNN's are
// a forward at the stride and a filter gradient, which need none, so a training layer may run the GEMM forward with those.
//   RULE     the fastest when the layer is placed, by convNdLayerContest: cuDNN's passes, the GEMMs, or the GEMM forward with
//            cuDNN's gradients.
//   LIBRARY  cuDNN's passes.
//   GEMM     the GEMMs, forward and backward (an FP16 layer trains as MIXED: the filter gradient's operands need the scaling that
//            cuDNN's pass has, ScaledFp16.h).
//   MIXED    the GEMM forward with cuDNN's gradients.
// The last three are for measuring and for tests: THOR_CONV_TRANSPOSE_FORM=rule, =library, =gemm or =mixed in the environment, or
// what a test set (std::nullopt restores the environment's). Read when a layer is stamped.
enum class ConvTransposeForm { RULE, LIBRARY, GEMM, MIXED };
[[nodiscard]] ConvTransposeForm parseConvTransposeForm(const char* text);  // null or empty: RULE
[[nodiscard]] ConvTransposeForm convTransposeForm();
void setConvTransposeFormForTests(std::optional<ConvTransposeForm> form);

// Whether a contest screens its engines on their first slot before it stamps the others. A contest of a small layer
// rotates its plans through up to 8 operand slots, and stamped every plan of both engines before it timed any; a stamp
// is not always cheap (cuDNN builds a grouped 3x3x3 forward's plan in 228 ms each time: 27 such stamps, about 6 s, in
// the contests of one 3-d ResNeXt layer, plans/Thor_Convolution_Performance_Log244). With the screen each engine is
// stamped on the first slot and run there; an engine with which the best the layer could run takes more than 1.5 times
// the best without it is not stamped on the others and is not what the layer runs. It is still timed, on its one slot,
// so the result has its times: of warm operands after a sample's first execution, and so lower than a network's.
// On unless THOR_CONVND_CONTEST_SCREEN=0, which is for measuring the screen and for tests.
[[nodiscard]] bool convNdLayerContestScreens();
// A test's setting, in the environment's place; nullopt gives it back.
void setConvNdLayerContestScreenForTests(std::optional<bool> screens);

// For tests and the layer benchmark: the contests timed since the process began (not the cached answers), the last of
// them, and forgetting every kept result.
[[nodiscard]] uint64_t convNdLayerContestsTimed();
[[nodiscard]] std::optional<ConvNdLayerContestResult> lastConvNdLayerContest();
void clearConvNdLayerContestsForTests();

}  // namespace ThorImplementation

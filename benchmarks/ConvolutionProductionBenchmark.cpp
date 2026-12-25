// Thor's Convolution1d, Convolution2d and Convolution3d as production runs them: the plans a placed network stamps for
// the public layer, timed cold to well under the event clock's 2 us grid.
//
// What runs. Every row places real networks (input, a gradient rivet so the layer computes dX as it does inside a
// model, the layer, a rivet, the output, SGD at a learning rate of 1e-20 so repeated runs leave the weights as they
// were), runs one pass through the layer's own forward and backward (which stamps its plans), and times the very plans
// the layer stamped (CustomLayer::stampedPlansForDiagnostics). Nothing is rebuilt by hand: the engine, the epilogue,
// the compute dtype and the backward are the layer's. The backward is the plan training executes: dX, dW and dBias, and
// the optimizer update where the layer fuses it into the plan (the stages column shows it).
//
// How it is timed (the method of benchmarks/ColdTiming.h, which the reduction audits share, applied to stamped plans).
// A stamped plan is bound to its tensors, so cold operands come from several placed instances of the same layer, each
// with its own tensors, run round robin: between two runs of one instance the others move at least 3 x L2 bytes
// (instances = 1 + ceil(3 x L2 / footprint), at most --max-instances; rotation_mib says what a row got, and rows under
// 3 x L2 of rotation are partly warm). Each sample times about --interval-us of back-to-back runs and divides by their
// count, so the event clock's ~2 us grid is a fraction of a percent; a hold kernel keeps the GPU busy while the host
// queues the sample (TimingContestHold.h), so the GPU never waits on the host. The median of --samples samples.
// Plans that may run on any stream (Thor's own kernels) all run on the benchmark's stream. Plans that must run on their
// stamping stream (cuDNN convolution, stream plan temporaries) run there, each run waiting on the one before through an
// event; the cost of that hand-over (hop_us, timed the same way with no work between the events) is subtracted.
// warm: one instance's plan back to back on the same operands.
//
// Suites (--suite): production (the cases below, from real networks), sweep (one factor at a time around a base shape
// per rank: channels, odd channel counts, channel ratios, groups from depthwise to dense, filter sizes and shapes,
// stride, dilation, spatial size, batch, padding), random (--random shapes drawn from --seed, for the corners the other
// two miss), large (depthwise filters past the sweep's 11 x 11 and 5 x 5 x 5, to and past what the direct kernels take:
// what a layer costs where it falls to the library). The path column names the suite.
//
// Rows (one per layer, layout, case, dtype, activation, lengths):
//   layer         conv1d, conv2d or conv3d
//   layout        dense, or ragged (conv1d only: packed [A, C] values, B rows of up to W)
//   engine        what the layer ran on: direct (Thor's direct kernels), cudnn, and for a ragged mixing layer nd_ragged
//                 (the N-d family's ragged kernels) or gemm_fold (the GEMMs and folds), read off its stamped plans
//                 (RaggedMixConv1dDirect.h), forward+backward where the two differ as below. A conv2d or
//                 conv3d row's, and a dense conv1d row's that is not the 1-d direct kernels' (DirectConv1dStage.h: its
//                 engine is the N-d kernels or cuDNN, as a conv2d row's), is read off its stamped plans: a training
//                 layer's is forward+backward where the two
//                 differ (cudnn+direct: cuDNN's forward, the kernels' backward), and the row's is inference/training
//                 where those differ (a layer that times both engines when it is placed chooses for each direction:
//                 the contested column). With --convnd-kernels=rule,direct,cudnn,mixed such a row is run by the
//                 layers' rule, then by each setting (Impl::setConvNdLayerKernelsForTests), as the rows after it
//   lengths       ragged rows: full (every row W), uniform (1 ... W), short (1 ... W / 4); dense: -
//   active        output positions: N x the output's spatial size dense, the active values ragged
//   fwd_us        the inference forward (an inference-only placement), cold; fwd_warm_us warm
//   train_fwd_us  the training forward (what it keeps for the backward included), cold
//   bwd_us        the backward plan, cold; bwd_warm_us warm
//   step_us       train_fwd_us + bwd_us
//   fwd_tbps      (x + w + y bytes) / fwd_us; bwd_tbps (2 x + y + 2 w bytes: x, dX, dY, w, dW) / bwd_us
//   copy_tbps     a device copy moving the forward's bytes, from the copy curve (ColdTiming::copyCurve); fwd_of_copy and
//                 bwd_of_copy are fwd_tbps and bwd_tbps over it
//   instances, rotation_mib, chained, hop_us, launches: how the row was timed
//   fwd_stages, bwd_stages   the plans' stage kinds, and an OutputCopy for each output the plan copies into its
//                 destination after its stages
//   input_gradient  1 when the layer computes dX (a rivet before it, as inside a model); 0 for a network input's layer
//                 (the stem), whose backward is dW and dBias only
//   gflop         the convolution's forward GFLOP (2 x output positions x C_out x C_in / groups x taps); the backward
//                 does it twice (dX, dW), or once without dX
//   fwd_tflops, bwd_tflops   gflop over the time
//   gemm_tflops   the roof for the dtype: a large cuBLAS GEMM measured at startup (BF16/FP16 with FP32 accumulation,
//                 FP32 storage with TF32 compute, as Thor's FP32 convolutions may use)
//   fwd_roof_us, bwd_roof_us   the larger of flop / gemm_tflops and the copy time of the direction's bytes: the least
//                 time the work could take on this GPU. For direct (CUDA-core) kernels the FLOP side is optimistic
//   fwd_of_roof, bwd_of_roof   roof over measured time (1.0 is at the roof)
//   regime        compute when the forward's FLOP time exceeds its copy time, else memory
//   infer_place_ms, train_place_ms   wall time of the row's first placement and pass through the layer (stamping and
//                 plan selection); later rows of the same convolution reuse the cached selections
//   fwd_stage_us, train_fwd_stage_us, bwd_stage_us   each stage of the plan timed by itself, cold, in the order of the
//                 stages columns (--no-stages skips them). Stages the plan overlaps on helper lanes are timed alone,
//                 so the parts can add up to more than the plan
//   fwd_host_us, train_fwd_host_us, bwd_host_us: the host's time to queue one run of the plan (the median over the cold
//                 samples); hold_overruns: the cold samples of the three whose queueing took longer than the hold in
//                 front of them, so the GPU may have waited on the host inside the timed span (0 where the hold held)
//   fwd_clear_write_us, fwd_clear_copy_us, bwd_clear_write_us, bwd_clear_copy_us (--clear-timing; else -): the first
//                 instance's inference forward and its backward timed by itself: one run between the events, after
//                 the cache is emptied and then a hold (the layers' contest's sample through patch 2230,
//                 ConvNdLayerContest.h); emptied by a write of 2 x L2 (every line the run evicts is one to write back)
//                 and by a copy of L2 bytes onto L2 others (half of what it leaves is read lines, as a rotation's are)
//   fwd_hold_copy_us, bwd_hold_copy_us (--clear-timing): the same run after the hold and then the copy, so it follows
//                 memory traffic at once and not the hold's idle stream: the contest's sample now
//   fwd_primed_us, bwd_primed_us (--clear-timing; - with one instance): as hold_copy, with the second instance's run
//                 between the copy and the timed run: the same kernels ran just before, on other operands, as in a
//                 rotation
//   fwd_fed_us, bwd_fed_us (--clear-timing): as hold_copy, with the run's upstream operand written between the copy and
//                 the timed run (the layer's x for the forward, its dY for the backward, copied onto itself from a
//                 spare): what the layer before it in a network has just written, so it is in the cache as far as it
//                 fits, and everything else the run reads is not
//   fwd_as_contest_us, bwd_as_contest_us: the layer's own plan timed as the layers' contest times a plan
//                 (ConvNdLayerContest.h): by Impl::runTimedContest (two candidates that are both this plan), the cache
//                 emptied by the copy and then the plan's upstream operand written by a fill kernel before every sample
//                 (the layer's x for the forward, its dY for the backward: as the layer before it, or after it, leaves
//                 it in a network). The time of the layer as its network runs it, and what the contest columns are to
//                 be read against. The fill leaves the operand a constant, so it is the last timing of the instance
//   train_fwd_as_contest_us: the training layer's forward plan timed the same way (its x written before every
//                 sample), after every other timing of the row. With bwd_as_contest_us, what the training contest's
//                 two columns (train_fwd_contest_us, train_bwd_contest_us) are to be read against: the contest's
//                 time of an engine's forward and backward against the layer's own plans on that engine
//                 Against fwd_us and bwd_us all of these say what each way of timing one run does to each engine's time
//   train_fwd_hold_copy_us, train_fwd_primed_us (--clear-timing; - with one instance): the first instance's training
//                 forward as fwd_hold_copy_us and fwd_primed_us
//   train_fwd_after_bwd_us, bwd_after_fwd_us (--clear-timing; - with one instance): as primed, with the second
//                 instance's plan of the other direction in front of the timed run (its backward before the training
//                 forward, its training forward before the backward): other kernels of the same size ran just
//                 before, on other operands, as another layer's do in a network. At the primed number, a run by
//                 itself costs more only after an idle device; at the hold_copy number, after any kernels but its own
//   kernels       the --convnd-kernels choice the row ran under; a ragged mixing row's --ragged-mix choice (conv1d
//                 rows neither reaches, the 1-d direct kernels': -)
//   contested     1 when the layer timed the direct kernels against cuDNN when it was placed (ConvNdLayerContest.h)
//   infer_contest_us, train_fwd_contest_us, train_bwd_contest_us   what that contest measured, direct|cudnn: the
//                 forward of the inference layer, and the forward and the backward of the training layer, each by
//                 itself (- without a contest; inf for an engine that did not run; a screened-out engine's one sample)
//
// Usage: thor_conv_production_benchmark [--suite=production[,sweep,random,large]] [--random=24] [--seed=1]
//            [--layers=conv1d,conv2d,conv3d] [--layouts=dense,ragged] [--dtypes=bf16,fp32]
//            [--activations=gelu,relu[,swish][,none]] [--lengths=full,uniform[,short]] [--case=NAME[,NAME...]]
//            [--modes=train,infer] [--samples=9] [--interval-us=1000] [--max-instances=64] [--no-stages] [--csv=FILE]
//            [--depthwise] [--clear-timing] [--convnd-kernels=rule[,direct][,cudnn][,mixed]]
//            [--ragged-mix=rule[,gemm]] [--network-input] [--forward-as-dgrad]
// --forward-as-dgrad (nothing else runs): for each selected conv2d or conv3d case at stride 1 with same padding and odd
// taps, cuDNN's forward, its backward-data pass, and the forward run as the backward-data pass of the convolution the
// other way round (x in the place of dY, the filter with its taps reversed and each group's input and output channels
// exchanged: CudnnConvNdPassProbe.h). Each a graph of its own timed by Thor's plan contest, operands cold; the third's
// values against the first's.
// A row whose layer timed its engines when it was placed is followed by "# contest" lines: each engine's samples a
// direction in the order taken (us an execution), the host's queueing of an execution, the executions a sample, the
// samples taken again, and the stage kinds of the plan the contest timed.
// --depthwise keeps the depthwise cases only (groups == C_in == C_out); for conv1d those are the direct kernels' rows.
// --convnd-kernels: what Convolution2d and Convolution3d layers the direct kernels cover run on, and dense
// Convolution1d layers that are not the 1-d direct kernels' (the default: rule, the layers' own, a depthwise layer
// the direct kernels and other groups the faster of the two, a direction, by the layer's contest, which at rank 1 a
// depthwise layer has too; direct: the direct kernels wherever they cover; cudnn: the library, as every other layer;
// mixed: cuDNN's forward with the kernels' backward for training, cuDNN for inference; any of them together, run in
// that order). A choice whose answer an earlier one of the row already is does not run again: a row the direct kernels do
// not take runs once, and a depthwise row once on them and once on cuDNN (not on the mix).
// --ragged-mix: what a ragged channel-mixing Convolution1d layer's stage runs on (RaggedMixConv1dDirect.h; the default:
// rule, the N-d family's ragged kernels wherever they take a direction; gemm: the GEMMs and folds; both together, run
// in that order). gemm does not run again for a row the rule's ran on the GEMMs every way.
// --network-input: every row as a network's first layer, its input a network input: no dX (input_gradient 0).
// The output's header names what the environment set for a dense Conv1d's direct kernels (DirectConv1dStage.h): which
// kernels, and the share of the device's blocks their launches fill (1 where it is not set).

#include "DeepLearning/Api/Layers/Activations/Gelu.h"
#include "DeepLearning/Api/Layers/Activations/Relu.h"
#include "DeepLearning/Api/Layers/Activations/Swish.h"
#include "DeepLearning/Api/Layers/Learning/Convolution1d.h"
#include "DeepLearning/Api/Layers/Learning/Convolution2d.h"
#include "DeepLearning/Api/Layers/Learning/Convolution3d.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Layers/Utility/RaggedNetworkInput.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Api/Network/StampedNetwork.h"
#include "DeepLearning/Api/Optimizers/Sgd.h"
#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Implementation/Tensor/RowPartitionDescriptor.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/CudnnFrontendPlanContest.h"
#include "Utilities/Common/Event.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Common/TimingContestHold.h"
#include "Utilities/Expression/ConvNdLayerContest.h"
#include "Utilities/Expression/CudnnConvNdPassProbe.h"
#include "Utilities/Expression/DirectConv1dStage.h"
#include "Utilities/Expression/DirectConvNdStage.h"
#include "Utilities/Expression/RaggedMixConv1dDirect.h"
#include "Utilities/Expression/StampedEquation.h"
#include "benchmarks/ColdTiming.h"
#include "benchmarks/RaggedRowLengths.h"
#include "test/DeepLearning/Api/Helpers/GradientRivet.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

namespace Api = Thor;
namespace Impl = ThorImplementation;
namespace Cold = ThorImplementation::ReductionBenchmarking::ColdTiming;
using DataType = ThorImplementation::DataType;
using ThorImplementation::Tensor;
using ThorImplementation::TensorDescriptor;
using ThorImplementation::TensorPlacement;

enum class Padding { CAUSAL, SAME, VALID };

// One convolution. rank 1: size {W}, filter {R}; rank 2: {H, W}, {R, S}; rank 3: {D, H, W}, {T, R, S}. Batch N (ragged:
// B rows of up to W). One stride and one dilation for every spatial dimension.
struct Shape {
    std::string name;
    uint32_t rank;
    uint32_t n;
    uint64_t c_in;
    std::vector<uint64_t> size;
    uint64_t c_out;
    std::vector<uint32_t> filter;
    uint32_t stride, dilation, groups;
    Padding padding;
    bool input_gradient = true;  // false: the layer reads a network input, and its backward has no dX
};

// conv1d: depthwise across channel counts, tap counts, dilation, stride and small batches (the direct kernels: ragged,
// and dense within DirectConv1d::denseDepthwiseCovers); the grouped and mixing shapes the layer sends to cuDNN (dense)
// or the GEMM and fold (ragged).
// conv2d: ResNet-50 stages (the 7x7 stem, with and without dX, 3x3 at each width, 1x1 projections, the strided 1x1
// downsample), a strided 3x3, MobileNet depthwise and its 1x1 expand and project, ConvNeXt 7x7 depthwise, ResNeXt
// groups, a wide U-Net decoder level, and batch 1. conv3d: video 3x3x3 at two sizes, a 1x1x1 projection and a
// depthwise 3x3x3 at two sizes; a 3-d ResNeXt-101's grouped 3x3x3 at its four stages (32 groups of 4, 8, 16 and 32
// channels, a 16-frame 112x112 clip: 8x28x28, 4x14x14, 2x7x7, 1x4x4).
const std::vector<Shape> kShapes = {
    {"dw_c256_r3_causal", 1, 32, 256, {1024}, 256, {3}, 1, 1, 256, Padding::CAUSAL},
    {"dw_c1024_r4_causal", 1, 16, 1024, {2048}, 1024, {4}, 1, 1, 1024, Padding::CAUSAL},
    {"dw_c4096_r4_causal", 1, 8, 4096, {2048}, 4096, {4}, 1, 1, 4096, Padding::CAUSAL},
    {"dw_c1024_r7_same", 1, 16, 1024, {2048}, 1024, {7}, 1, 1, 1024, Padding::SAME},
    {"dw_c1024_r4_d4_causal", 1, 16, 1024, {2048}, 1024, {4}, 1, 4, 1024, Padding::CAUSAL},
    {"dw_c512_r31_same", 1, 32, 512, {1024}, 512, {31}, 1, 1, 512, Padding::SAME},
    {"dw_c768_r63_same", 1, 8, 768, {2048}, 768, {63}, 1, 1, 768, Padding::SAME},
    {"dw_c768_r128_same", 1, 4, 768, {512}, 768, {128}, 1, 1, 768, Padding::SAME},
    {"dw_c1024_r4_s2_valid", 1, 16, 1024, {2048}, 1024, {4}, 2, 1, 1024, Padding::VALID},
    {"dw_c1024_r4_causal_n1", 1, 1, 1024, {2048}, 1024, {4}, 1, 1, 1024, Padding::CAUSAL},
    {"dw_c64_r3_small", 1, 8, 64, {128}, 64, {3}, 1, 1, 64, Padding::CAUSAL},
    {"grp2_c1024_r3_same", 1, 16, 1024, {2048}, 1024, {3}, 1, 1, 512, Padding::SAME},
    {"grp4_c1024_r3_same", 1, 16, 1024, {2048}, 1024, {3}, 1, 1, 256, Padding::SAME},
    {"grp4_c1024_r7_same", 1, 16, 1024, {2048}, 1024, {7}, 1, 1, 256, Padding::SAME},
    {"grp8_c1024_r3_same", 1, 16, 1024, {2048}, 1024, {3}, 1, 1, 128, Padding::SAME},
    {"grp4_c1024_r3_causal_n1", 1, 1, 1024, {2048}, 1024, {3}, 1, 1, 256, Padding::CAUSAL},
    {"grp16_c1024_r3_same", 1, 16, 1024, {2048}, 1024, {3}, 1, 1, 64, Padding::SAME},
    {"grp32_c1024_r3_same", 1, 16, 1024, {2048}, 1024, {3}, 1, 1, 32, Padding::SAME},
    {"grp64_c512_r3_causal", 1, 16, 512, {1024}, 512, {3}, 1, 1, 8, Padding::CAUSAL},
    {"mix_c256_r3_causal", 1, 32, 256, {1024}, 256, {3}, 1, 1, 1, Padding::CAUSAL},
    {"mix_c1024_r3_causal", 1, 16, 1024, {1024}, 1024, {3}, 1, 1, 1, Padding::CAUSAL},
    {"audio_c80_c512_r3_same", 1, 8, 80, {3000}, 512, {3}, 1, 1, 1, Padding::SAME},
    {"grp32_c1024_r3_same_n1", 1, 1, 1024, {2048}, 1024, {3}, 1, 1, 32, Padding::SAME},

    {"r50_stem_7x7_s2", 2, 32, 3, {224, 224}, 64, {7, 7}, 2, 1, 1, Padding::SAME},
    {"r50_stem_7x7_s2_nodx", 2, 32, 3, {224, 224}, 64, {7, 7}, 2, 1, 1, Padding::SAME, false},
    {"r50_3x3_c64_56", 2, 32, 64, {56, 56}, 64, {3, 3}, 1, 1, 1, Padding::SAME},
    {"r50_1x1_c256_c64_56", 2, 32, 256, {56, 56}, 64, {1, 1}, 1, 1, 1, Padding::VALID},
    {"r50_1x1_c64_c256_56", 2, 32, 64, {56, 56}, 256, {1, 1}, 1, 1, 1, Padding::VALID},
    {"r50_1x1_c256_c512_s2_56", 2, 32, 256, {56, 56}, 512, {1, 1}, 2, 1, 1, Padding::VALID},
    {"r50_3x3_c128_s2_56", 2, 32, 128, {56, 56}, 128, {3, 3}, 2, 1, 1, Padding::SAME},
    {"r50_3x3_c128_28", 2, 32, 128, {28, 28}, 128, {3, 3}, 1, 1, 1, Padding::SAME},
    {"r50_3x3_c256_14", 2, 32, 256, {14, 14}, 256, {3, 3}, 1, 1, 1, Padding::SAME},
    {"r50_3x3_c512_7", 2, 32, 512, {7, 7}, 512, {3, 3}, 1, 1, 1, Padding::SAME},
    {"mbv2_dw3x3_c144_56", 2, 32, 144, {56, 56}, 144, {3, 3}, 1, 1, 144, Padding::SAME},
    {"mbv2_dw3x3_c576_14", 2, 32, 576, {14, 14}, 576, {3, 3}, 1, 1, 576, Padding::SAME},
    {"mbv2_1x1_c24_c144_56", 2, 32, 24, {56, 56}, 144, {1, 1}, 1, 1, 1, Padding::VALID},
    {"mbv2_1x1_c144_c24_56", 2, 32, 144, {56, 56}, 24, {1, 1}, 1, 1, 1, Padding::VALID},
    {"cnx_dw7x7_c96_56", 2, 32, 96, {56, 56}, 96, {7, 7}, 1, 1, 96, Padding::SAME},
    {"cnx_dw7x7_c384_14", 2, 32, 384, {14, 14}, 384, {7, 7}, 1, 1, 384, Padding::SAME},
    {"rnx_3x3_c256_g32_28", 2, 32, 256, {28, 28}, 256, {3, 3}, 1, 1, 32, Padding::SAME},
    {"unet_3x3_c64_256", 2, 8, 64, {256, 256}, 64, {3, 3}, 1, 1, 1, Padding::SAME},
    {"r50_3x3_c256_14_n1", 2, 1, 256, {14, 14}, 256, {3, 3}, 1, 1, 1, Padding::SAME},

    {"vid_3x3x3_c64_16x56", 3, 4, 64, {16, 56, 56}, 64, {3, 3, 3}, 1, 1, 1, Padding::SAME},
    {"vid_3x3x3_c128_8x28", 3, 8, 128, {8, 28, 28}, 128, {3, 3, 3}, 1, 1, 1, Padding::SAME},
    {"vid_1x1x1_c256_c64_8x28", 3, 8, 256, {8, 28, 28}, 64, {1, 1, 1}, 1, 1, 1, Padding::VALID},
    {"vid_dw3x3x3_c128_8x28", 3, 8, 128, {8, 28, 28}, 128, {3, 3, 3}, 1, 1, 128, Padding::SAME},
    {"vid_dw3x3x3_c64_16x56", 3, 4, 64, {16, 56, 56}, 64, {3, 3, 3}, 1, 1, 64, Padding::SAME},
    {"rnx3d_3x3x3_c128_g32_8x28", 3, 8, 128, {8, 28, 28}, 128, {3, 3, 3}, 1, 1, 32, Padding::SAME},
    {"rnx3d_3x3x3_c256_g32_4x14", 3, 8, 256, {4, 14, 14}, 256, {3, 3, 3}, 1, 1, 32, Padding::SAME},
    {"rnx3d_3x3x3_c512_g32_2x7", 3, 8, 512, {2, 7, 7}, 512, {3, 3, 3}, 1, 1, 32, Padding::SAME},
    {"rnx3d_3x3x3_c1024_g32_1x4", 3, 8, 1024, {1, 4, 4}, 1024, {3, 3, 3}, 1, 1, 32, Padding::SAME},
    // The same network's third and fourth stages (16 and 32 channels a group, which the direct kernels do not run) on
    // larger inputs: a 64 frame clip at 112 x 112, and a 16 frame clip at 224 x 224.
    {"rnx3d_3x3x3_c512_g32_8x7", 3, 8, 512, {8, 7, 7}, 512, {3, 3, 3}, 1, 1, 32, Padding::SAME},
    {"rnx3d_3x3x3_c1024_g32_4x4", 3, 8, 1024, {4, 4, 4}, 1024, {3, 3, 3}, 1, 1, 32, Padding::SAME},
    {"rnx3d_3x3x3_c512_g32_2x14", 3, 8, 512, {2, 14, 14}, 512, {3, 3, 3}, 1, 1, 32, Padding::SAME},
    {"rnx3d_3x3x3_c1024_g32_1x7", 3, 8, 1024, {1, 7, 7}, 1024, {3, 3, 3}, 1, 1, 32, Padding::SAME},
};

const char* dtypeName(DataType dtype) {
    switch (dtype) {
        case DataType::FP32:
            return "fp32";
        case DataType::BF16:
            return "bf16";
        case DataType::FP16:
            return "fp16";
        default:
            return "?";
    }
}

uint64_t elementBytes(DataType dtype) { return dtype == DataType::FP32 ? 4 : 2; }

const char* paddingName(Padding padding) {
    switch (padding) {
        case Padding::CAUSAL:
            return "causal";
        case Padding::SAME:
            return "same";
        case Padding::VALID:
            return "valid";
    }
    return "?";
}

std::string joinDims(const std::vector<uint64_t>& dims) {
    std::string out;
    for (uint64_t d : dims) out += (out.empty() ? "" : "x") + std::to_string(d);
    return out;
}

std::string joinDims(const std::vector<uint32_t>& dims) {
    std::string out;
    for (uint32_t d : dims) out += (out.empty() ? "" : "x") + std::to_string(d);
    return out;
}

// One example's input dims: every convolution is channels-last, [spatial..., C].
std::vector<uint64_t> exampleDims(const Shape& shape) {
    std::vector<uint64_t> dims(shape.size.begin(), shape.size.end());
    dims.push_back(shape.c_in);
    return dims;
}

// The output's spatial size: same and causal keep ceil(in / stride), valid drops the filter's dilated reach.
std::vector<uint64_t> outputSize(const Shape& shape) {
    std::vector<uint64_t> out;
    for (size_t i = 0; i < shape.size.size(); ++i) {
        const uint64_t in = shape.size[i];
        if (shape.padding == Padding::VALID) {
            const uint64_t reach = static_cast<uint64_t>(shape.dilation) * (shape.filter[i] - 1) + 1;
            out.push_back(in >= reach ? (in - reach) / shape.stride + 1 : 0);
        } else {
            out.push_back((in + shape.stride - 1) / shape.stride);
        }
    }
    return out;
}

uint64_t product(const std::vector<uint64_t>& v) {
    uint64_t p = 1;
    for (uint64_t x : v) p *= x;
    return p;
}

uint64_t product(const std::vector<uint32_t>& v) {
    uint64_t p = 1;
    for (uint32_t x : v) p *= x;
    return p;
}

std::vector<std::string> splitList(const std::string& text) {
    std::vector<std::string> out;
    size_t start = 0;
    while (start <= text.size()) {
        const size_t comma = text.find(',', start);
        const std::string item = text.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        if (!item.empty()) out.push_back(item);
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return out;
}

bool contains(const std::vector<std::string>& list, const std::string& item) {
    return std::find(list.begin(), list.end(), item) != list.end();
}

Tensor randomGpuTensor(DataType dtype, const std::vector<uint64_t>& dims, Stream& stream) {
    Tensor tensor(TensorPlacement(TensorPlacement::MemDevices::GPU, stream.getGpuNum()), TensorDescriptor(dtype, dims));
    tensor.fillRandom(-1.0, 1.0, stream);
    return tensor;
}

// What a conv2d or conv3d layer ran on, by its forward plan's stages.
std::string engineOfStages(const std::string& stages) { return stages.find("DirectConvNd") != std::string::npos ? "direct" : "cudnn"; }

// A ragged mixing layer's engine, read off a plan: what its mixing stage says it runs on (RaggedMixConv1dDirect.h).
std::string mixEngineOf(const Impl::StampedExecutionPlan& plan) {
    for (const Impl::StageIoDiagnostic& io : plan.stageIoDiagnostics()) {
        if (io.detail == Impl::kRaggedMixOnDirectKernels) return "nd_ragged";
    }
    return "gemm_fold";
}

std::string joinStages(const Impl::StampedExecutionPlan& plan) {
    std::string out;
    for (const std::string& name : plan.stageKindNames()) {
        if (!out.empty()) out += '|';
        out += name;
    }
    // An output the plan copies into its destination after its stages (no stage could write it there).
    for (size_t copy = 0; copy < plan.outputCopyCountForDiagnostics(); ++copy) out += "|OutputCopy";
    return out;
}

// Row lengths for a ragged mix (seeded, so every case and dtype sees the same rows; thor_convnd_kernel_benchmark's
// --ragged rows are these).
using ThorImplementation::BenchmarkRows::rowLengths;

std::string format(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
std::string format(const char* fmt, ...) {
    char buffer[8192];
    va_list args;
    va_start(args, fmt);
    std::vsnprintf(buffer, sizeof(buffer), fmt, args);
    va_end(args);
    return buffer;
}

// A name that says the shape: rank, batch, channels, size, filter, stride, dilation, groups, padding.
std::string shapeName(const char* prefix, const Shape& shape) {
    return format("%s%ud_n%u_c%llu-%llu_%s_k%s_s%u_d%u_g%u_%s", prefix, shape.rank, shape.n,
                  static_cast<unsigned long long>(shape.c_in), static_cast<unsigned long long>(shape.c_out),
                  joinDims(shape.size).c_str(), joinDims(shape.filter).c_str(), shape.stride, shape.dilation, shape.groups,
                  paddingName(shape.padding));
}

// The sweep: one factor at a time around a base shape per rank, so a weak region shows as a trend, not one bad row.
std::vector<Shape> sweepShapes() {
    std::vector<Shape> out;
    const auto add = [&](uint32_t rank, uint32_t n, uint64_t c_in, std::vector<uint64_t> size, uint64_t c_out,
                         std::vector<uint32_t> filter, uint32_t stride, uint32_t dilation, uint32_t groups, Padding padding) {
        Shape shape{"", rank, n, c_in, std::move(size), c_out, std::move(filter), stride, dilation, groups, padding};
        shape.name = shapeName("sw", shape);
        for (const Shape& existing : out) {
            if (existing.name == shape.name) return;
        }
        out.push_back(std::move(shape));
    };
    const Padding same = Padding::SAME;

    // conv2d, base: N 32, 128 -> 128 channels, 28 x 28, 3 x 3.
    const auto add2 = [&](uint32_t n, uint64_t c_in, uint64_t h, uint64_t w, uint64_t c_out, uint32_t r, uint32_t s_, uint32_t stride,
                          uint32_t dilation, uint32_t groups, Padding padding) {
        add(2, n, c_in, {h, w}, c_out, {r, s_}, stride, dilation, groups, padding);
    };
    add2(32, 128, 28, 28, 128, 3, 3, 1, 1, 1, same);
    for (uint64_t c : {8, 16, 32, 64, 256, 512, 1024}) add2(32, c, 28, 28, c, 3, 3, 1, 1, 1, same);  // channels
    for (uint64_t c : {3, 12, 20, 100}) add2(32, c, 28, 28, c, 3, 3, 1, 1, 1, same);                 // not a multiple of 8
    add2(32, 64, 56, 56, 256, 1, 1, 1, 1, 1, Padding::VALID);                                          // expand, project
    add2(32, 256, 56, 56, 64, 1, 1, 1, 1, 1, Padding::VALID);
    add2(32, 512, 7, 7, 2048, 1, 1, 1, 1, 1, Padding::VALID);
    add2(32, 2048, 7, 7, 512, 1, 1, 1, 1, 1, Padding::VALID);
    add2(32, 3, 112, 112, 32, 3, 3, 2, 1, 1, same);                                                    // a 3-channel stem
    for (uint64_t cg : {2, 4, 8, 16, 32, 64, 128}) add2(32, 256, 28, 28, 256, 3, 3, 1, 1, 256 / cg, same);  // groups
    for (uint64_t cg : {2, 4, 8, 16}) add2(32, 256, 56, 56, 256, 3, 3, 2, 1, 256 / cg, same);                 // groups at a stride
    for (uint64_t c : {32, 96, 384, 1024}) {                                                           // depthwise
        for (uint32_t k : {3, 5, 7}) add2(32, c, 28, 28, c, k, k, 1, 1, static_cast<uint32_t>(c), same);
    }
    for (uint64_t c : {96, 384}) {                                                                     // depthwise, large filters
        for (uint32_t k : {9, 11}) add2(32, c, 28, 28, c, k, k, 1, 1, static_cast<uint32_t>(c), same);
    }
    add2(32, 96, 56, 56, 96, 3, 3, 2, 1, 96, same);
    add2(32, 384, 28, 28, 384, 3, 3, 1, 2, 384, same);
    for (uint32_t k : {1, 5, 7}) add2(32, 128, 28, 28, 128, k, k, 1, 1, 1, same);                      // filter size
    add2(32, 192, 17, 17, 192, 1, 7, 1, 1, 1, same);                                                   // 1 x 7, 7 x 1
    add2(32, 192, 17, 17, 192, 7, 1, 1, 1, 1, same);
    add2(32, 128, 28, 28, 128, 1, 1, 2, 1, 1, Padding::VALID);                                         // stride 2
    add2(32, 128, 28, 28, 128, 3, 3, 2, 1, 1, same);
    for (uint32_t d : {2, 4}) add2(32, 128, 28, 28, 128, 3, 3, 1, d, 1, same);                         // dilation
    for (uint64_t h : {7, 14, 56, 112}) add2(32, 128, h, h, 128, 3, 3, 1, 1, 1, same);                 // spatial size
    add2(32, 128, 16, 128, 128, 3, 3, 1, 1, 1, same);                                                  // not square
    for (uint32_t n : {1, 4, 128}) add2(n, 128, 28, 28, 128, 3, 3, 1, 1, 1, same);                     // batch
    add2(32, 128, 28, 28, 128, 3, 3, 1, 1, 1, Padding::VALID);                                         // padding

    // conv3d, base: N 8, 64 -> 64 channels, 8 x 28 x 28, 3 x 3 x 3.
    const auto add3 = [&](uint32_t n, uint64_t c_in, std::vector<uint64_t> size, uint64_t c_out, std::vector<uint32_t> filter,
                          uint32_t stride, uint32_t groups) {
        add(3, n, c_in, std::move(size), c_out, std::move(filter), stride, 1, groups, same);
    };
    add3(8, 64, {8, 28, 28}, 64, {3, 3, 3}, 1, 1);
    for (uint64_t c : {16, 256}) add3(8, c, {8, 28, 28}, c, {3, 3, 3}, 1, 1);
    add3(8, 64, {8, 28, 28}, 64, {3, 3, 3}, 1, 64);    // depthwise
    add3(8, 64, {8, 28, 28}, 64, {5, 5, 5}, 1, 64);
    add3(8, 128, {8, 28, 28}, 128, {3, 3, 3}, 1, 32);  // 4 channels a group
    add3(8, 128, {8, 28, 28}, 128, {3, 3, 3}, 1, 8);   // 16 a group
    add3(8, 128, {8, 28, 28}, 128, {3, 3, 3}, 2, 32);  // 4 a group at a stride
    add3(8, 64, {8, 28, 28}, 64, {1, 1, 1}, 1, 1);
    add3(8, 64, {8, 28, 28}, 64, {5, 5, 5}, 1, 1);
    add3(8, 64, {8, 28, 28}, 64, {3, 1, 1}, 1, 1);     // (2+1)D: temporal only, spatial only
    add3(8, 64, {8, 28, 28}, 64, {1, 3, 3}, 1, 1);
    add3(8, 64, {8, 28, 28}, 64, {3, 3, 3}, 2, 1);
    add3(32, 64, {4, 14, 14}, 64, {3, 3, 3}, 1, 1);
    add3(4, 64, {16, 56, 56}, 64, {3, 3, 3}, 1, 1);
    add3(1, 64, {8, 28, 28}, 64, {3, 3, 3}, 1, 1);

    // conv1d, base: N 16, 512 channels, 2048 wide, 3 taps. Dense: depthwise is the 1-d direct kernels' (at a stride or
    // a width that changes, up to 32 taps where the stride and the dilation share no factor); groups of up to 16
    // channels, and what is left of depthwise, the faster of the N-d direct kernels and cuDNN when the layer is placed
    // (--convnd-kernels); every other shape cuDNN's.
    const auto add1 = [&](uint32_t n, uint64_t c_in, uint64_t w, uint64_t c_out, uint32_t r, uint32_t stride, uint32_t dilation,
                          uint32_t groups, Padding padding) {
        add(1, n, c_in, {w}, c_out, {r}, stride, dilation, groups, padding);
    };
    add1(16, 512, 2048, 512, 3, 1, 1, 512, same);
    for (uint64_t c : {64, 256, 2048}) add1(16, c, 2048, c, 3, 1, 1, static_cast<uint32_t>(c), same);  // depthwise channels
    for (uint64_t c : {64, 256, 1024}) add1(16, c, 2048, c, 3, 1, 1, 1, same);                         // mixing channels
    for (uint64_t cg : {2, 4, 8, 16, 64}) add1(16, 512, 2048, 512, 3, 1, 1, static_cast<uint32_t>(512 / cg), same);
    for (uint64_t cg : {4, 16}) add1(16, 512, 2048, 512, 3, 2, 1, static_cast<uint32_t>(512 / cg), same);  // groups at a stride
    for (uint64_t cg : {4, 16}) add1(16, 512, 2048, 512, 7, 1, 1, static_cast<uint32_t>(512 / cg), same);  // groups and taps
    for (uint32_t r : {15, 31}) {  // filters of several kernels a direction on ragged rows (--ragged-mix)
        for (uint64_t cg : {4, 16}) add1(16, 512, 2048, 512, r, 1, 1, static_cast<uint32_t>(512 / cg), same);
    }
    add1(16, 512, 2048, 512, 3, 1, 8, 128, same);                                                      // groups at a dilation
    for (uint64_t c : {8, 16}) add1(16, c, 2048, c, 3, 1, 1, 1, same);                                 // few channels, dense
    add1(16, 512, 2048, 512, 3, 1, 1, 1, same);
    for (uint32_t r : {1, 7, 15, 23, 31, 39, 47, 51, 55, 59, 63, 127}) add1(16, 512, 2048, 512, r, 1, 1, 512, same);  // depthwise taps
    for (uint32_t r : {1, 7}) add1(16, 512, 2048, 512, r, 1, 1, 1, same);                              // mixing taps
    add1(16, 512, 2048, 512, 4, 1, 1, 512, Padding::CAUSAL);
    add1(16, 512, 2048, 512, 3, 2, 1, 512, same);                                                      // stride
    add1(16, 512, 2048, 512, 3, 2, 1, 1, same);
    add1(16, 512, 2048, 512, 7, 2, 1, 512, same);                                                      // depthwise: stride and taps
    add1(16, 512, 2048, 512, 15, 4, 1, 512, same);
    for (uint32_t r : {47, 63}) add1(16, 512, 2048, 512, r, 2, 1, 512, same);                          // long filters at a stride
    add1(16, 512, 2048, 512, 33, 8, 1, 512, same);  // a strand that holds 240 floats with 34 sums: a long window of x
    add1(16, 512, 2048, 512, 3, 1, 1, 512, Padding::VALID);                                            // the rows shorten
    for (uint32_t d : {2, 8}) add1(16, 512, 2048, 512, 3, 1, d, 512, same);                            // dilation
    for (uint32_t r : {7, 15, 31, 63}) add1(16, 512, 2048, 512, r, 1, 2, 512, same);                   // dilation and taps
    add1(128, 512, 128, 512, 3, 1, 1, 512, same);                                                      // width, batch
    add1(2, 512, 16384, 512, 3, 1, 1, 512, same);
    add1(1, 512, 2048, 512, 3, 1, 1, 512, same);
    add1(16, 512, 2048, 2048, 1, 1, 1, 1, same);
    return out;
}

// Depthwise filters past the sweep's, by the sweep's names with lg for sw. The direct kernels take a filter of up to
// DirectConvNd::kMaxTaps taps (32 x 32) whose rows of taps a window thread holds, in window kernels of its parts; a
// layer they do not take is the library's, and runs once whatever --convnd-kernels is.
std::vector<Shape> largeFilterShapes() {
    std::vector<Shape> out;
    const auto add = [&](uint32_t n, uint64_t c, std::vector<uint64_t> size, std::vector<uint32_t> filter) {
        Shape shape{"", static_cast<uint32_t>(size.size()), n, c, std::move(size), c, std::move(filter), 1, 1, static_cast<uint32_t>(c),
                    Padding::SAME};
        shape.name = shapeName("lg", shape);
        out.push_back(std::move(shape));
    };
    // The sweep's base (N 32, 384 channels, 28 x 28) on from 11 x 11: three, three, five and seven window kernels a
    // forward.
    for (uint32_t k : {13, 15, 17, 21}) add(32, 384, {28, 28}, {k, k});
    // RepLKNet-31B's four stages: sixteen, fifteen, fourteen and three window kernels a forward. Zip 2160's run
    // (plans/Thor_Convolution_Performance_Log61), when the kernels stopped at 343 taps: the library took 26.6 and
    // 31.1 ms a step (BF16 and FP32) on the 31 x 31 row, 10.9 and 13.9 on 29 x 29, 3.8 and 5.5 on 27 x 27.
    add(32, 128, {56, 56}, {31, 31});
    add(32, 256, {28, 28}, {29, 29});
    add(32, 512, {14, 14}, {27, 27});
    add(32, 1024, {7, 7}, {13, 13});
    // A row of taps no window thread holds: two window kernels of half of it each (cut on the last axis).
    add(32, 128, {16, 128}, {1, 71});
    // conv3d, the sweep's base (N 8, 64 channels, 8 x 28 x 28): 7 x 7 x 7 in seven window kernels a forward; 3 x 9 x 9
    // has a plane of taps no window thread holds, and is five kernels of taps of its middle axis.
    add(8, 64, {8, 28, 28}, {7, 7, 7});
    add(8, 64, {8, 28, 28}, {3, 9, 9});
    return out;
}

// Random shapes from seed, for the corners the sweep misses: a rank, channels (multiples of 8 and not), a channels a
// group from depthwise to dense, filter, stride, dilation, padding and size; then the largest batch (of 1 ... 64) that
// keeps the training footprint under 512 MiB and the forward under 0.5 TFLOP.
std::vector<Shape> randomShapes(uint32_t count, uint64_t seed) {
    std::mt19937_64 rng(seed);
    const auto pick = [&](const auto& list) { return list[rng() % list.size()]; };
    const auto chance = [&](double p) { return std::uniform_real_distribution<double>(0.0, 1.0)(rng) < p; };
    const std::vector<uint64_t> channels = {3, 4, 8, 12, 16, 24, 32, 48, 64, 96, 100, 128, 192, 256, 384, 512, 768, 1024};
    std::vector<Shape> out;
    for (uint32_t attempt = 0; out.size() < count && attempt < 100 * count; ++attempt) {
        Shape shape;
        const double r = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
        shape.rank = r < 0.3 ? 1 : r < 0.75 ? 2 : 3;
        shape.c_in = pick(channels);
        const double g = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
        uint64_t per_group = shape.c_in;  // dense
        if (g < 0.25) {
            per_group = 1;
        } else if (g < 0.45) {
            per_group = pick(std::vector<uint64_t>{2, 4, 8});
        } else if (g < 0.6) {
            per_group = pick(std::vector<uint64_t>{16, 32, 64});
        }
        if (shape.c_in % per_group != 0) per_group = shape.c_in;
        shape.groups = static_cast<uint32_t>(shape.c_in / per_group);
        if (per_group == 1) {
            shape.c_out = shape.c_in;
        } else {
            const double ratio = pick(std::vector<double>{0.25, 0.5, 1.0, 1.0, 2.0, 4.0});
            shape.c_out = std::max<uint64_t>(shape.groups, static_cast<uint64_t>(std::llround(shape.c_in * ratio)) / shape.groups * shape.groups);
        }
        uint32_t k = 1;
        if (shape.rank == 1) {
            k = pick(std::vector<uint32_t>{1, 3, 4, 7, 15, 31});
        } else if (shape.rank == 2) {
            k = pick(std::vector<uint32_t>{1, 3, 3, 3, 5, 7});
        } else {
            k = pick(std::vector<uint32_t>{1, 3, 3});
        }
        shape.filter.assign(shape.rank, k);
        shape.stride = chance(0.25) ? 2 : 1;
        shape.dilation = k > 1 && chance(0.15) ? 2 : 1;
        if (shape.rank == 1 && (k % 2 == 0 || chance(0.3))) {
            shape.padding = Padding::CAUSAL;
        } else {
            shape.padding = chance(0.15) ? Padding::VALID : Padding::SAME;
        }
        if (shape.rank == 1) {
            shape.size = {pick(std::vector<uint64_t>{128, 512, 1024, 2048, 4096, 16384})};
        } else if (shape.rank == 2) {
            const uint64_t h = pick(std::vector<uint64_t>{7, 14, 28, 56, 112});
            shape.size = {h, chance(0.2) ? 2 * h : h};
        } else {
            const uint64_t h = pick(std::vector<uint64_t>{14, 28, 56});
            shape.size = {pick(std::vector<uint64_t>{4, 8, 16}), h, h};
        }
        shape.n = 1;
        const auto fits = [&](uint32_t n) {
            Shape trial = shape;
            trial.n = n;
            uint64_t out_positions = n;
            for (size_t i = 0; i < trial.size.size(); ++i) {
                const uint64_t in = trial.size[i];
                if (trial.padding == Padding::VALID) {
                    const uint64_t reach = static_cast<uint64_t>(trial.dilation) * (trial.filter[i] - 1) + 1;
                    if (in < reach) return false;
                    out_positions *= (in - reach) / trial.stride + 1;
                } else {
                    out_positions *= (in + trial.stride - 1) / trial.stride;
                }
            }
            uint64_t in_positions = n;
            for (uint64_t s : trial.size) in_positions *= s;
            const double bytes = 4.0 * (2.0 * in_positions * trial.c_in + 2.0 * out_positions * trial.c_out);
            const double flop = 2.0 * out_positions * trial.c_out * (trial.c_in / trial.groups) * product(trial.filter);
            return bytes <= 512.0 * 1024 * 1024 && flop <= 0.5e12;
        };
        if (!fits(1)) continue;
        for (uint32_t n : {64u, 32u, 16u, 8u, 4u, 2u}) {
            if (fits(n)) {
                shape.n = n;
                break;
            }
        }
        shape.name = shapeName(format("rnd%llu_%zu_", static_cast<unsigned long long>(seed), out.size()).c_str(), shape);
        out.push_back(std::move(shape));
    }
    return out;
}

// The roof for a dtype: one large cuBLAS GEMM (8192^3), FP32 accumulation, TF32 compute for FP32 storage, the best of
// five samples of four runs. Measured rather than taken from a spec sheet, as the copy curve is.
double gemmTflops(DataType dtype, Stream& stream) {
    constexpr int64_t n = 8192;
    const Tensor a = randomGpuTensor(dtype, {static_cast<uint64_t>(n), static_cast<uint64_t>(n)}, stream);
    const Tensor b = randomGpuTensor(dtype, {static_cast<uint64_t>(n), static_cast<uint64_t>(n)}, stream);
    Tensor c(TensorPlacement(TensorPlacement::MemDevices::GPU, stream.getGpuNum()),
             TensorDescriptor(dtype, {static_cast<uint64_t>(n), static_cast<uint64_t>(n)}));
    stream.synchronize();
    const cudaDataType_t type = dtype == DataType::FP32 ? CUDA_R_32F : dtype == DataType::BF16 ? CUDA_R_16BF : CUDA_R_16F;
    const cublasComputeType_t compute = dtype == DataType::FP32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
    cublasHandle_t handle = nullptr;
    if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasCreate failed");
    cublasSetStream(handle, stream.getStream());
    const float alpha = 1.0f, beta = 0.0f;
    const auto gemm = [&]() {
        const cublasStatus_t status = cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, a.getMemPtr(), type, n,
                                                   b.getMemPtr(), type, n, &beta, c.getMemPtr(), type, n, compute,
                                                   CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cublasGemmEx failed");
    };
    for (int i = 0; i < 3; ++i) gemm();
    double best_us = 1e30;
    for (int sample = 0; sample < 5; ++sample) {
        Event start = stream.putEvent(true);
        for (int i = 0; i < 4; ++i) gemm();
        Event stop = stream.putEvent(true, true);
        best_us = std::min(best_us, 1000.0 * stop.synchronizeAndReportElapsedTimeInMilliseconds(start) / 4.0);
    }
    cublasDestroy(handle);
    return 2.0 * n * n * n / (best_us * 1e6);
}

// One instance's plan: what to run, with which runtime scalars, and the stream it was stamped on. stage >= 0 runs that
// stage alone (StampedExecutionPlan::runStageForDiagnostics).
struct InstancePlan {
    std::shared_ptr<Impl::StampedExecutionPlan> plan;
    std::unordered_map<std::string, float> runtime_scalars;
    int stage = -1;
};

struct Timing {
    double cold_us = 0.0;
    double warm_us = 0.0;
    double hop_us = 0.0;   // per run, subtracted from cold_us (chained only)
    uint64_t launches = 0; // runs per sample
    bool chained = false;
    double host_us = 0.0;        // the host's queueing of one run: the median over the cold samples
    uint64_t hold_overruns = 0;  // cold samples whose queueing outlasted the hold in front of them
};

// Rotating runs of one plan per instance (see the file comment).
class RotationTimer {
   public:
    RotationTimer(int samples, double interval_us, Stream& bench) : samples_(samples), interval_us_(interval_us), bench_(bench) {}

    Timing time(const std::vector<InstancePlan>& instances) {
        Timing timing;
        if (instances.empty()) throw std::runtime_error("no instances to time");
        std::vector<Stream> streams;
        for (const InstancePlan& instance : instances) {
            if (instance.plan == nullptr) throw std::runtime_error("an instance has no stamped plan");
            const bool bound = instance.plan->runsOnlyOnStampingStream();
            timing.chained = timing.chained || bound;
            streams.push_back(instance.plan->stampingStream());
        }
        const size_t count = instances.size();

        // One run of instance i. Chained: on its stamping stream, after the run before it (prev).
        std::optional<Event> prev;
        const auto run = [&](size_t i) {
            const InstancePlan& instance = instances[i];
            if (!timing.chained) {
                runPlan(instance, bench_);
                return;
            }
            Stream& stream = streams[i];
            if (prev.has_value()) stream.waitEvent(prev.value());
            runPlan(instance, stream);
            prev = stream.putEvent();
        };
        const auto hop = [&](size_t i) {
            Stream& stream = streams[i];
            if (prev.has_value()) stream.waitEvent(prev.value());
            prev = stream.putEvent();
        };
        const auto finish = [&]() {
            if (timing.chained && prev.has_value()) bench_.waitEvent(prev.value());
        };
        const auto syncAll = [&]() {
            bench_.synchronize();
            for (Stream& stream : streams) stream.synchronize();
        };

        // Load every instance once; then a probe of one round, behind a hold, for the per-run time and the host's
        // queueing time.
        for (size_t i = 0; i < count; ++i) run(i);
        finish();
        syncAll();
        prev.reset();
        Impl::holdStreamForTimingContest(bench_, 2000);
        Event probe_start = bench_.putEvent(true);
        if (timing.chained) prev = probe_start;
        const auto queue_start = std::chrono::steady_clock::now();
        for (size_t i = 0; i < count; ++i) run(i);
        finish();
        const double host_per_run_us =
            std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - queue_start).count() / count;
        Event probe_stop = bench_.putEvent(true, true);
        const double probe_us = 1000.0 * probe_stop.synchronizeAndReportElapsedTimeInMilliseconds(probe_start) / count;
        syncAll();
        prev.reset();

        // Runs per sample: about interval_us of GPU time, at least one round, and few enough that the host queues them
        // within the hold's reach.
        uint64_t launches = Cold::launchesPerSample(probe_us, interval_us_, 16384);
        launches = std::max<uint64_t>(launches, count);
        const double host_cap = 15000.0 / std::max(host_per_run_us, 0.1);
        launches = std::max<uint64_t>(1, std::min<uint64_t>(launches, static_cast<uint64_t>(host_cap)));
        timing.launches = launches;
        const uint32_t hold_us = static_cast<uint32_t>(std::clamp(1.3 * host_per_run_us * launches + 100.0, 100.0, 20000.0));

        // Samples: hold, start, `launches` runs round robin, stop. queued_us: the host's time from the hold's launch to
        // the last run's, which the hold has to outlast for the GPU not to wait on the host inside the timed span.
        const auto sample = [&](const std::function<void(size_t)>& step, double* queued_us) {
            prev.reset();
            const auto queue_start = std::chrono::steady_clock::now();
            Impl::holdStreamForTimingContest(bench_, hold_us);
            Event start = bench_.putEvent(true);
            if (timing.chained) prev = start;
            size_t next = 0;
            for (uint64_t l = 0; l < launches; ++l) {
                step(next);
                next = next + 1 == count ? 0 : next + 1;
            }
            finish();
            if (queued_us != nullptr) {
                *queued_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - queue_start).count();
            }
            Event stop = bench_.putEvent(true, true);
            const double us = 1000.0 * stop.synchronizeAndReportElapsedTimeInMilliseconds(start) / static_cast<double>(launches);
            syncAll();
            return us;
        };
        std::vector<double> cold, hops, host;
        for (int s = 0; s < samples_; ++s) {
            double queued_us = 0.0;
            cold.push_back(sample(run, &queued_us));
            host.push_back(queued_us / static_cast<double>(launches));
            if (queued_us > static_cast<double>(hold_us)) ++timing.hold_overruns;
            if (timing.chained) hops.push_back(sample(hop, nullptr));
        }
        timing.cold_us = Cold::median(cold);
        timing.host_us = Cold::median(host);
        if (timing.chained) {
            timing.hop_us = Cold::median(hops);
            timing.cold_us = std::max(timing.cold_us - timing.hop_us, 0.0);
        }

        // Warm: the first instance back to back on its own stream (or the benchmark's).
        Stream warm_stream = timing.chained ? streams[0] : bench_;
        const InstancePlan& first = instances[0];
        for (int i = 0; i < 3; ++i) runPlan(first, warm_stream);
        warm_stream.synchronize();
        std::vector<double> warm;
        for (int s = 0; s < samples_; ++s) {
            Impl::holdStreamForTimingContest(warm_stream, hold_us);
            Event start = warm_stream.putEvent(true);
            for (uint64_t l = 0; l < launches; ++l) runPlan(first, warm_stream);
            Event stop = warm_stream.putEvent(true, true);
            warm.push_back(1000.0 * stop.synchronizeAndReportElapsedTimeInMilliseconds(start) / static_cast<double>(launches));
        }
        timing.warm_us = Cold::median(warm);
        return timing;
    }

    // What the stream runs in front of the one timed run of timeAlone (--clear-timing).
    enum class Lead {
        CLEAR_HOLD,        // the cache emptied, then the hold: the layers' contest's sample through patch 2230
        HOLD_CLEAR,        // the hold, then the cache emptied: the contest's sample now
        HOLD_CLEAR_PRIME,  // the hold, the cache emptied, then another instance's run: the same kernels just ran
        HOLD_CLEAR_FEED,   // the hold, the cache emptied, then the run's upstream operand written
    };

    // One instance's plan timed by itself: one run between the events; the median of the samples, us. `clear` queues
    // what empties the cache on the stream; `primer` (HOLD_CLEAR_PRIME) is another instance of the same layer; `feed`
    // (HOLD_CLEAR_FEED) queues the write of the operand the layer before would have written. On the plan's own stream
    // where it has to run there; a primer that has to run on its own stream is handed to and from before the start
    // event, so the hand-over is not timed.
    double timeAlone(const InstancePlan& instance,
                     Lead lead,
                     const std::function<void(Stream&)>& clear,
                     const InstancePlan* primer = nullptr,
                     const std::function<void(Stream&)>& feed = {}) {
        if (instance.plan == nullptr) throw std::runtime_error("an instance has no stamped plan");
        const bool prime = lead == Lead::HOLD_CLEAR_PRIME;
        if (prime && (primer == nullptr || primer->plan == nullptr)) throw std::runtime_error("no other instance to run first");
        if (lead == Lead::HOLD_CLEAR_FEED && !feed) throw std::runtime_error("nothing writes the upstream operand");
        Stream stream = instance.plan->runsOnlyOnStampingStream() ? instance.plan->stampingStream() : bench_;
        const bool primer_bound = prime && primer->plan->runsOnlyOnStampingStream();
        Stream primer_stream = primer_bound ? primer->plan->stampingStream() : stream;
        runPlan(instance, stream);
        stream.synchronize();
        const auto queue_start = std::chrono::steady_clock::now();
        runPlan(instance, stream);
        const double host_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - queue_start).count();
        stream.synchronize();
        // The hold outlasts the queueing of all that follows it: what empties the cache, the primer's run, the run.
        const uint32_t hold_us = static_cast<uint32_t>(std::clamp((prime ? 4.0 : 2.0) * host_us + 100.0, 100.0, 20000.0));
        std::vector<double> samples;
        for (int s = 0; s < std::max(samples_, 15); ++s) {
            if (lead == Lead::CLEAR_HOLD) clear(stream);
            Impl::holdStreamForTimingContest(stream, hold_us);
            if (lead != Lead::CLEAR_HOLD) clear(stream);
            if (lead == Lead::HOLD_CLEAR_FEED) feed(stream);
            if (prime && primer_bound) {
                Event cleared = stream.putEvent();
                primer_stream.waitEvent(cleared);
                runPlan(*primer, primer_stream);
                Event primed = primer_stream.putEvent();
                stream.waitEvent(primed);
            } else if (prime) {
                runPlan(*primer, stream);
            }
            Event start = stream.putEvent(true);
            runPlan(instance, stream);
            Event stop = stream.putEvent(true, true);
            samples.push_back(1000.0 * stop.synchronizeAndReportElapsedTimeInMilliseconds(start));
            stream.synchronize();
            if (primer_bound) primer_stream.synchronize();
        }
        return Cold::median(samples);
    }

    // The plan timed by the timed contest the layers' contest runs (Impl::runTimedContest): two candidates that are
    // both this plan, one execution a sample; its prepare is `clear` and then `feed`, which writes the plan's upstream
    // operand as the contest writes its slots'. The first candidate's score, us: what the layers' contest would read
    // of the layer's own plan on the layer's own tensors.
    double timeAsContest(const InstancePlan& instance,
                         const std::function<void(Stream&)>& clear,
                         const std::function<void(Stream&)>& feed) {
        if (instance.plan == nullptr) throw std::runtime_error("an instance has no stamped plan");
        Stream stream = instance.plan->runsOnlyOnStampingStream() ? instance.plan->stampingStream() : bench_;
        std::array<Impl::CudnnFrontendContestCandidate, 2> candidates;
        candidates[0].plan_index = 0;
        candidates[1].plan_index = 1;
        Impl::runTimedContest(
            stream,
            {&candidates[0], &candidates[1]},
            [](const Impl::CudnnFrontendContestCandidate&) {},
            [&](int) { runPlan(instance, stream); },
            "The layer benchmark's",
            /*max_launches_per_sample=*/1,
            [&]() {
                clear(stream);
                feed(stream);
            });
        stream.synchronize();
        if (candidates[0].failed || !std::isfinite(candidates[0].score_ms)) {
            throw std::runtime_error("the timed contest did not time the plan: " + candidates[0].rejection_reason);
        }
        return 1000.0 * static_cast<double>(candidates[0].score_ms);
    }

   private:
    static void runPlan(const InstancePlan& instance, Stream& stream) {
        if (instance.stage >= 0) {
            instance.plan->runStageForDiagnostics(static_cast<size_t>(instance.stage), stream, instance.runtime_scalars);
            return;
        }
        if (instance.runtime_scalars.empty()) {
            instance.plan->runOn(stream);
        } else {
            instance.plan->runOn(stream, instance.runtime_scalars);
        }
    }

    int samples_;
    double interval_us_;
    Stream& bench_;
};

// Each stage of the instances' plan timed by itself ("a|b|c" in microseconds); a one-stage plan is its whole time.
std::string stageTimes(RotationTimer& timer, const std::vector<InstancePlan>& instances, double whole_us) {
    const size_t stages = instances.front().plan->stageCountForDiagnostics();
    if (stages <= 1) return format("%.2f", whole_us);
    std::string out;
    for (size_t stage = 0; stage < stages; ++stage) {
        std::vector<InstancePlan> one = instances;
        for (InstancePlan& instance : one) instance.stage = static_cast<int>(stage);
        out += (out.empty() ? "" : "|") + format("%.2f", timer.time(one).cold_us);
    }
    return out;
}

// A placed network around one convolution layer, after one pass through the layer's own forward (and backward when
// training), so its plans are stamped and hold this pass's state.
struct PlacedLayer {
    std::unique_ptr<Api::Network> network;
    std::shared_ptr<Api::PlacedNetwork> placed;
    std::shared_ptr<Impl::CustomLayer> layer;
    std::string engine;      // a conv1d row's that the layers' setting does not reach; else read off its plans
    bool contested = false;  // the layer times both engines when it is placed
    // Whether the layers' setting (--convnd-kernels) reaches the layer: a conv2d or conv3d one, and a dense conv1d one
    // that is not the 1-d direct kernels' (the N-d kernels or cuDNN). Not a ragged row, nor a DirectConv1d one.
    bool settable = true;
};

std::shared_ptr<Api::Activation> activationFor(const std::string& activation) {
    if (activation == "relu") return Api::Relu::Builder().build();
    if (activation == "gelu") return Api::Gelu::Builder().build();
    if (activation == "swish") return Api::Swish::Builder().build();
    if (activation == "none") return nullptr;
    throw std::invalid_argument("unknown activation " + activation);
}

PlacedLayer placeLayer(const Shape& shape,
                       bool ragged,
                       DataType dtype,
                       const std::string& activation,
                       const std::vector<uint64_t>& host_offsets,
                       bool inference,
                       Stream& stream) {
    PlacedLayer out;
    out.network = std::make_unique<Api::Network>(shape.name + (ragged ? "_ragged" : "_dense") + (inference ? "_infer" : "_train"));
    Api::Network& network = *out.network;

    std::optional<Api::RaggedTensor> ragged_input;
    std::optional<Api::Tensor> feature_input;
    if (ragged) {
        ragged_input = Api::RaggedNetworkInput::Builder()
                           .network(network)
                           .name("tokens")
                           .valuesDataType(dtype)
                           .offsetsDataType(DataType::UINT32)
                           .trailingDimensions({shape.c_in})
                           .maxValuesPerRow(shape.size[0])
                           .build();
    } else {
        const std::vector<uint64_t> dims = exampleDims(shape);
        Api::NetworkInput input = Api::NetworkInput::Builder().network(network).name("input").dimensions(dims).dataType(dtype).build();
        feature_input = input.getFeatureOutput().value();
    }
    // The rivet makes the layer compute dX, as a layer inside a model does; without it the layer reads the network
    // input, as a stem does, and computes no dX.
    const Api::Tensor input_values = ragged ? ragged_input->getValues() : feature_input.value();
    std::optional<Api::GradientRivet> input_rivet;
    if (shape.input_gradient) input_rivet = Api::GradientRivet::Builder().network(network).tensor(input_values).build();
    const Api::Tensor riveted = shape.input_gradient ? input_rivet->getFeatureOutput().value() : input_values;
    const std::shared_ptr<Api::Activation> act = activationFor(activation);

    uint64_t layer_id = 0;
    Api::Tensor conv_output;
    if (shape.rank == 1) {
        Api::Convolution1d::Builder builder;
        builder.network(network).numOutputChannels(static_cast<uint32_t>(shape.c_out)).filterWidth(shape.filter[0]).groups(shape.groups).hasBias(true);
        if (ragged) {
            builder.featureInput(Api::RaggedTensor(riveted, ragged_input->getRowPartitionToken(), shape.size[0]));
        } else {
            builder.featureInput(riveted);
            builder.stride(shape.stride);
        }
        builder.dilation(shape.dilation);
        if (shape.padding == Padding::CAUSAL) {
            builder.causalPadding();
        } else if (shape.padding == Padding::SAME) {
            builder.samePadding();
        } else {
            builder.validPadding();
        }
        if (act != nullptr) {
            builder.activation(act);
        } else {
            builder.noActivation();
        }
        Api::Convolution1d conv = builder.build();
        out.engine = conv.usesDirectKernel() ? "direct" : conv.usesMixingGemm() ? "gemm_fold" : "cudnn";
        out.settable = !ragged && !conv.usesDirectKernel();
        out.contested = conv.contestsDirectKernel();
        conv_output = ragged ? conv.getRaggedFeatureOutput()->getValues() : conv.getFeatureOutput().value();
        layer_id = conv.getId();
    } else if (shape.rank == 2) {
        if (shape.padding == Padding::CAUSAL) throw std::invalid_argument("conv2d has no causal padding");
        Api::Convolution2d::Builder builder;
        builder.network(network)
            .featureInput(riveted)
            .numOutputChannels(static_cast<uint32_t>(shape.c_out))
            .filterHeight(shape.filter[0])
            .filterWidth(shape.filter[1])
            .groups(shape.groups)
            .verticalStride(shape.stride)
            .horizontalStride(shape.stride)
            .dilation(shape.dilation)
            .hasBias(true);
        if (shape.padding == Padding::SAME) {
            builder.samePadding();
        } else {
            builder.validPadding();
        }
        if (act != nullptr) {
            builder.activation(std::shared_ptr<Api::Activation>(act));
        } else {
            builder.noActivation();
        }
        Api::Convolution2d conv = builder.build();
        out.contested = conv.contestsDirectKernel();
        conv_output = conv.getFeatureOutput().value();
        layer_id = conv.getId();
    } else {
        if (shape.padding == Padding::CAUSAL) throw std::invalid_argument("conv3d has no causal padding");
        Api::Convolution3d::Builder builder;
        builder.network(network)
            .featureInput(riveted)
            .numOutputChannels(static_cast<uint32_t>(shape.c_out))
            .filterDepth(shape.filter[0])
            .filterHeight(shape.filter[1])
            .filterWidth(shape.filter[2])
            .groups(shape.groups)
            .depthStride(shape.stride)
            .verticalStride(shape.stride)
            .horizontalStride(shape.stride)
            .dilation(shape.dilation)
            .hasBias(true);
        if (shape.padding == Padding::SAME) {
            builder.samePadding();
        } else {
            builder.validPadding();
        }
        if (act != nullptr) {
            builder.activation(act);
        } else {
            builder.noActivation();
        }
        Api::Convolution3d conv = builder.build();
        out.contested = conv.contestsDirectKernel();
        conv_output = conv.getFeatureOutput().value();
        layer_id = conv.getId();
    }

    Api::GradientRivet output_rivet = Api::GradientRivet::Builder().network(network).tensor(conv_output).build();
    Api::NetworkOutput output = Api::NetworkOutput::Builder()
                                    .network(network)
                                    .name("output")
                                    .inputTensor(output_rivet.getFeatureOutput().value())
                                    .dataType(dtype)
                                    .build();
    (void)Api::Sgd::Builder().network(network).initialLearningRate(1e-20f).decay(0.0f).momentum(0.0f).build();

    out.placed = network.place(shape.n, inference);
    if (out.placed == nullptr) throw std::runtime_error("placement failed");
    Impl::StampedNetwork& stamped = out.placed->getStampedNetwork(0);
    out.layer = std::dynamic_pointer_cast<Impl::CustomLayer>(stamped.getPhysicalLayerFromApiLayer(layer_id));
    auto physical_output = std::dynamic_pointer_cast<Impl::NetworkOutput>(stamped.getPhysicalLayerFromApiLayer(output.getId()));
    if (out.layer == nullptr || physical_output == nullptr) throw std::runtime_error("the physical layer is not a CustomLayer");

    // One pass through the layer's own code.
    if (ragged) {
        const uint64_t capacity = static_cast<uint64_t>(shape.n) * shape.size[0];
        Tensor offsets_host(TensorPlacement(TensorPlacement::MemDevices::CPU),
                            TensorDescriptor(DataType::UINT32, {static_cast<uint64_t>(shape.n) + 1}));
        for (uint32_t i = 0; i <= shape.n; ++i) offsets_host.getMemPtr<uint32_t>()[i] = static_cast<uint32_t>(host_offsets[i]);
        // The network's managed offsets input (StampedNetwork.h exposes it under THOR_GTEST, as thor_tests builds it).
        stamped.getManagedPartitionOffsetsInputForTest(ragged_input->getRowPartitionId())
            ->forwardRowPartitionOffsets(offsets_host,
                                         false,
                                         Impl::RowPartitionDescriptor(shape.n, capacity, DataType::UINT32, shape.size[0]),
                                         shape.n,
                                         host_offsets);
        const Tensor values = randomGpuTensor(dtype, {capacity, shape.c_in}, stream);
        stream.synchronize();
        stamped.getNamedInput("tokens.values")->forward(values, false, shape.n);
    } else {
        std::vector<uint64_t> dims = {shape.n};
        const std::vector<uint64_t> example = exampleDims(shape);
        dims.insert(dims.end(), example.begin(), example.end());
        const Tensor x = randomGpuTensor(dtype, dims, stream);
        stream.synchronize();
        stamped.getNamedInput("input")->forward(x, false, shape.n);
    }
    physical_output->getOutputReadyEvent().synchronize();
    if (!inference) {
        Tensor error_input = out.layer->getErrorInputs()[0].value();
        Stream layer_stream = out.layer->getStreams()[0];
        error_input.fillRandom(-1.0, 1.0, layer_stream);
        out.layer->backward(error_input, shape.n);
        if (out.layer->getGradientUpdateStream().has_value()) {
            Stream gradient_stream = out.layer->getGradientUpdateStream().value();
            gradient_stream.synchronize();
        }
        layer_stream.synchronize();
    }
    return out;
}

struct Output {
    FILE* csv = nullptr;
    void row(const std::string& line) {
        std::printf("%s\n", line.c_str());
        std::fflush(stdout);
        if (csv != nullptr) {
            std::fprintf(csv, "%s\n", line.c_str());
            std::fflush(csv);
        }
    }
};

// A device tensor's values as floats, and a device tensor of floats' values: through FP32 on the device, since a copy
// changes the type or the placement, not both.
std::vector<float> valuesOf(const Tensor& device, Stream& stream) {
    Tensor floats = device;
    if (device.getDataType() != DataType::FP32) {
        floats = Tensor(device.getPlacement(), TensorDescriptor(DataType::FP32, device.getDimensions()));
        floats.copyFromAsync(device, stream);
    }
    Tensor host(TensorPlacement(TensorPlacement::MemDevices::CPU), floats.getDescriptor());
    host.copyFromAsync(floats, stream);
    stream.synchronize();
    const auto* values = static_cast<const float*>(host.getMemPtr());
    return std::vector<float>(values, values + host.getTotalNumElements());
}

Tensor deviceTensorOf(DataType dtype, const std::vector<uint64_t>& dims, const std::vector<float>& values, Stream& stream) {
    Tensor host(TensorPlacement(TensorPlacement::MemDevices::CPU), TensorDescriptor(DataType::FP32, dims));
    if (host.getTotalNumElements() != values.size())
        throw std::runtime_error("deviceTensorOf: the values are not the tensor's.");
    std::copy(values.begin(), values.end(), static_cast<float*>(host.getMemPtr()));
    const TensorPlacement device_placement(TensorPlacement::MemDevices::GPU, stream.getGpuNum());
    Tensor floats(device_placement, host.getDescriptor());
    floats.copyFromAsync(host, stream);
    Tensor device = floats;
    if (dtype != DataType::FP32) {
        device = Tensor(device_placement, TensorDescriptor(dtype, dims));
        device.copyFromAsync(floats, stream);
    }
    stream.synchronize();
    return device;
}

// --forward-as-dgrad: see the head.
void runForwardAsBackwardData(const std::vector<const std::pair<std::string, Shape>*>& selected, const std::vector<DataType>& dtypes, Stream& stream) {
    std::printf("Forward on cuDNN's backward-data engine: us a run by the plan contest (operands cold), the host's time to queue one, the winner\n");
    for (const auto* entry : selected) {
        const Shape& shape = entry->second;
        bool odd_taps = true;
        for (const uint32_t taps : shape.filter) odd_taps = odd_taps && taps % 2 == 1;
        if (shape.rank < 2 || shape.stride != 1 || shape.padding != Padding::SAME || !odd_taps) {
            std::printf("  %s: not a conv2d or conv3d at stride 1 with same padding and odd taps\n", shape.name.c_str());
            continue;
        }
        const uint64_t group_inputs = shape.c_in / shape.groups, group_outputs = shape.c_out / shape.groups, taps = product(shape.filter);
        // x and y [N, spatial..., C]; w [K, taps..., C / groups] and the transposed filter [C, taps..., K / groups].
        std::vector<uint64_t> x_dims{shape.n}, y_dims{shape.n}, w_dims{shape.c_out}, wt_dims{shape.c_in};
        x_dims.insert(x_dims.end(), shape.size.begin(), shape.size.end());
        y_dims.insert(y_dims.end(), shape.size.begin(), shape.size.end());
        w_dims.insert(w_dims.end(), shape.filter.begin(), shape.filter.end());
        wt_dims.insert(wt_dims.end(), shape.filter.begin(), shape.filter.end());
        x_dims.push_back(shape.c_in);
        y_dims.push_back(shape.c_out);
        w_dims.push_back(group_inputs);
        wt_dims.push_back(group_outputs);
        for (const DataType dtype : dtypes) {
            std::printf("  %s %s: C %llu -> %llu in %u groups, %s, filter %s, dilation %u; the filter %.1f KB\n", shape.name.c_str(), dtypeName(dtype),
                        static_cast<unsigned long long>(shape.c_in), static_cast<unsigned long long>(shape.c_out), shape.groups,
                        joinDims(shape.size).c_str(), joinDims(shape.filter).c_str(), shape.dilation,
                        static_cast<double>(shape.c_out * taps * group_inputs * elementBytes(dtype)) / 1.0e3);
            try {
                Impl::CudnnConvNdPassProbeSpec spec;
                for (const uint32_t axis_taps : shape.filter) {
                    spec.stride.push_back(1);
                    spec.dilation.push_back(shape.dilation);
                    spec.pre_padding.push_back(static_cast<int64_t>(shape.dilation) * (axis_taps - 1) / 2);
                    spec.post_padding.push_back(static_cast<int64_t>(shape.dilation) * (axis_taps - 1) / 2);
                }
                spec.dtype = dtype;
                Tensor x = randomGpuTensor(dtype, x_dims, stream), w = randomGpuTensor(dtype, w_dims, stream);
                Tensor dy = randomGpuTensor(dtype, y_dims, stream);
                Tensor y = randomGpuTensor(dtype, y_dims, stream), dx = randomGpuTensor(dtype, x_dims, stream);
                Tensor y_again = randomGpuTensor(dtype, y_dims, stream);
                Tensor w_transposed = deviceTensorOf(
                    dtype, wt_dims, Impl::forwardAsBackwardDataFilter(valuesOf(w, stream), shape.c_out, taps, group_inputs, shape.groups), stream);
                stream.synchronize();
                const auto row = [&](const char* name, const Impl::CudnnFusedConv1dProbeResult& result) {
                    if (!result.supported) {
                        std::printf("    %-26s cuDNN does not run it: %s (%lld plans, %zu built)\n", name, result.message.c_str(),
                                    static_cast<long long>(result.plans), result.candidates);
                        return;
                    }
                    std::printf("    %-26s %9.1f us, host %6.1f us  (%lld plans, %zu built) %s\n", name, result.us, result.host_us,
                                static_cast<long long>(result.plans), result.candidates, result.winner.c_str());
                };
                spec.pass = Impl::CudnnConv2dProbePass::FORWARD;
                const Impl::CudnnFusedConv1dProbeResult forward = Impl::probeCudnnConvNdPass(spec, x, w, y, stream);
                row("forward", forward);
                spec.pass = Impl::CudnnConv2dProbePass::BACKWARD_DATA;
                row("backward-data (dX)", Impl::probeCudnnConvNdPass(spec, dx, w, dy, stream));
                // x where the transposed convolution's dY is, the result where its dX is.
                const Impl::CudnnFusedConv1dProbeResult as_backward_data = Impl::probeCudnnConvNdPass(spec, y_again, w_transposed, x, stream);
                row("forward as backward-data", as_backward_data);
                if (forward.supported && as_backward_data.supported) {
                    const std::vector<float> a = valuesOf(y, stream), b = valuesOf(y_again, stream);
                    double difference = 0.0, largest = 0.0;
                    for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
                        difference = std::max(difference, std::fabs(static_cast<double>(a[i]) - b[i]));
                        largest = std::max(largest, std::fabs(static_cast<double>(a[i])));
                    }
                    std::printf("    forward as backward-data against the forward: %.2f of its time; largest difference %.3g of values up to %.3g\n",
                                as_backward_data.us / forward.us, difference, largest);
                }
            } catch (const std::exception& e) {
                std::printf("    failed: %s\n", e.what());
            }
            std::fflush(stdout);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<std::string> layers = {"conv1d", "conv2d", "conv3d"};
    std::vector<std::string> layouts = {"dense", "ragged"};
    std::vector<std::string> dtype_names = {"bf16", "fp32"};
    std::vector<std::string> activations = {"gelu", "relu"};
    std::vector<std::string> length_mixes = {"full", "uniform"};
    std::vector<std::string> modes = {"train", "infer"};
    bool network_input = false;
    std::vector<std::string> only_cases;
    bool depthwise_only = false;
    bool forward_as_dgrad = false;
    bool clear_timing = false;
    std::vector<std::string> convnd_kernels = {"rule"};
    std::vector<std::string> ragged_mix = {"rule"};
    std::vector<std::string> suites = {"production"};
    uint32_t random_count = 24;
    uint64_t seed = 1;
    bool stage_times = true;
    int samples = 9;
    double interval_us = 1000.0;
    uint64_t max_instances = 64;
    std::string csv_path;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto value = [&](const char* prefix) { return arg.substr(std::string(prefix).size()); };
        if (arg.rfind("--suite=", 0) == 0) {
            suites = splitList(value("--suite="));
        } else if (arg.rfind("--random=", 0) == 0) {
            random_count = static_cast<uint32_t>(std::stoul(value("--random=")));
        } else if (arg.rfind("--seed=", 0) == 0) {
            seed = std::stoull(value("--seed="));
        } else if (arg == "--no-stages") {
            stage_times = false;
        } else if (arg.rfind("--layers=", 0) == 0) {
            layers = splitList(value("--layers="));
        } else if (arg.rfind("--layouts=", 0) == 0) {
            layouts = splitList(value("--layouts="));
        } else if (arg.rfind("--dtypes=", 0) == 0) {
            dtype_names = splitList(value("--dtypes="));
        } else if (arg.rfind("--activations=", 0) == 0) {
            activations = splitList(value("--activations="));
        } else if (arg.rfind("--lengths=", 0) == 0) {
            length_mixes = splitList(value("--lengths="));
        } else if (arg.rfind("--modes=", 0) == 0) {
            modes = splitList(value("--modes="));
        } else if (arg.rfind("--case=", 0) == 0) {
            only_cases = splitList(value("--case="));
        } else if (arg.rfind("--samples=", 0) == 0) {
            samples = std::max(3, std::stoi(value("--samples=")));
        } else if (arg.rfind("--interval-us=", 0) == 0) {
            interval_us = std::max(50.0, std::stod(value("--interval-us=")));
        } else if (arg.rfind("--max-instances=", 0) == 0) {
            max_instances = std::max<uint64_t>(1, std::stoull(value("--max-instances=")));
        } else if (arg.rfind("--csv=", 0) == 0) {
            csv_path = value("--csv=");
        } else if (arg == "--clear-timing") {
            clear_timing = true;
        } else if (arg == "--depthwise") {
            depthwise_only = true;
        } else if (arg == "--forward-as-dgrad") {
            forward_as_dgrad = true;
        } else if (arg.rfind("--convnd-kernels=", 0) == 0) {
            convnd_kernels = splitList(value("--convnd-kernels="));
            for (const std::string& kernels : convnd_kernels) {
                if (kernels != "rule" && kernels != "direct" && kernels != "cudnn" && kernels != "mixed") {
                    std::fprintf(stderr, "--convnd-kernels takes rule, direct, cudnn and mixed, not %s\n", kernels.c_str());
                    return 2;
                }
            }
            if (convnd_kernels.empty()) {
                std::fprintf(stderr, "--convnd-kernels takes rule, direct, cudnn and mixed, one or more\n");
                return 2;
            }
            // In this order, each once: the rule's run and the direct kernels' say whether a later one is the same row.
            std::vector<std::string> ordered;
            for (const char* kernels : {"rule", "direct", "cudnn", "mixed"}) {
                if (std::find(convnd_kernels.begin(), convnd_kernels.end(), kernels) != convnd_kernels.end()) ordered.push_back(kernels);
            }
            convnd_kernels = ordered;
        } else if (arg == "--network-input") {
            network_input = true;
        } else if (arg.rfind("--ragged-mix=", 0) == 0) {
            const std::vector<std::string> asked = splitList(value("--ragged-mix="));
            for (const std::string& kernels : asked) {
                if (kernels != "rule" && kernels != "gemm") {
                    std::fprintf(stderr, "--ragged-mix takes rule and gemm, not %s\n", kernels.c_str());
                    return 2;
                }
            }
            if (asked.empty()) {
                std::fprintf(stderr, "--ragged-mix takes rule and gemm, one or both\n");
                return 2;
            }
            // In this order, each once: the rule's run says whether a later one is the same row.
            ragged_mix.clear();
            for (const char* kernels : {"rule", "gemm"}) {
                if (std::find(asked.begin(), asked.end(), kernels) != asked.end()) ragged_mix.push_back(kernels);
            }
        } else {
            std::fprintf(stderr,
                         "usage: %s [--suite=production[,sweep,random,large]] [--random=24] [--seed=1] "
                         "[--layers=conv1d,conv2d,conv3d] [--layouts=dense,ragged] [--dtypes=bf16,fp32] "
                         "[--activations=gelu,relu[,swish][,none]] [--lengths=full,uniform[,short]] [--case=NAME[,NAME...]] "
                         "[--modes=train,infer] [--samples=9] [--interval-us=1000] [--max-instances=64] [--no-stages] "
                         "[--csv=FILE] [--depthwise] [--clear-timing] [--convnd-kernels=rule[,direct][,cudnn][,mixed]] "
                         "[--ragged-mix=rule[,gemm]] [--network-input] [--forward-as-dgrad]\n",
                         argv[0]);
            return 2;
        }
    }
    std::vector<DataType> dtypes;
    for (const std::string& name : dtype_names) {
        if (name == "fp32") {
            dtypes.push_back(DataType::FP32);
        } else if (name == "bf16") {
            dtypes.push_back(DataType::BF16);
        } else if (name == "fp16") {
            dtypes.push_back(DataType::FP16);
        } else {
            std::fprintf(stderr, "unknown dtype %s\n", name.c_str());
            return 2;
        }
    }

    Output out;
    if (!csv_path.empty()) {
        out.csv = std::fopen(csv_path.c_str(), "w");
        if (out.csv == nullptr) {
            std::fprintf(stderr, "cannot open %s\n", csv_path.c_str());
            return 2;
        }
    }

    const int gpu = 0;
    Stream bench(gpu);
    cudaDeviceProp properties;
    cudaGetDeviceProperties(&properties, gpu);
    const uint64_t l2_bytes = static_cast<uint64_t>(properties.l2CacheSize);
    RotationTimer timer(samples, interval_us, bench);
    // --clear-timing: what empties the cache before a run. A write of 2 x L2 (the layers' contest's through patch 2230),
    // and a copy of L2 bytes onto L2 others, which leaves the cache half read lines and half written ones (the
    // contest's now).
    std::optional<Tensor> clear_write, clear_from, clear_to;
    if (l2_bytes != 0) {
        const TensorPlacement clear_placement(TensorPlacement::MemDevices::GPU, gpu);
        if (clear_timing) clear_write.emplace(clear_placement, TensorDescriptor(DataType::UINT8, {2 * l2_bytes}));
        clear_from.emplace(clear_placement, TensorDescriptor(DataType::UINT8, {l2_bytes}));
        clear_to.emplace(clear_placement, TensorDescriptor(DataType::UINT8, {l2_bytes}));
        clear_from->memsetAsync(bench, 1);
        bench.synchronize();
    }
    const auto clearByWrite = [&](Stream& stream) { clear_write->memsetAsync(stream, 0); };
    const auto clearByCopy = [&](Stream& stream) { clear_to->copyFromAsync(clear_from.value(), stream); };
    // --clear-timing's timings of one plan by itself, after fwd_clear_write_us and fwd_clear_copy_us (or the
    // backward's): hold_copy, primed, fed, as_contest (the file comment). operands: the layer's feature inputs for a
    // forward, its error inputs for a backward (the first is what the layer before it writes).
    struct AloneTimings {
        std::string clear_write_us = "-", clear_copy_us = "-", hold_copy_us = "-", primed_us = "-", fed_us = "-", as_contest_us = "-";
    };
    const auto timeAlone = [&](const std::vector<InstancePlan>& plans, const std::vector<std::optional<Tensor>>& operands) {
        AloneTimings alone;
        const InstancePlan& first = plans.front();
        if (clear_write.has_value()) {
            alone.clear_write_us = format("%.2f", timer.timeAlone(first, RotationTimer::Lead::CLEAR_HOLD, clearByWrite));
            alone.clear_copy_us = format("%.2f", timer.timeAlone(first, RotationTimer::Lead::CLEAR_HOLD, clearByCopy));
            alone.hold_copy_us = format("%.2f", timer.timeAlone(first, RotationTimer::Lead::HOLD_CLEAR, clearByCopy));
            if (plans.size() > 1) {
                alone.primed_us = format("%.2f", timer.timeAlone(first, RotationTimer::Lead::HOLD_CLEAR_PRIME, clearByCopy, &plans[1]));
            }
        }
        if (operands.empty() || !operands.front().has_value()) return alone;
        Tensor operand = operands.front().value();
        if (clear_write.has_value()) {
            Tensor spare(operand.getPlacement(), operand.getDescriptor());
            spare.copyFromAsync(operand, bench);
            bench.synchronize();
            alone.fed_us = format("%.2f", timer.timeAlone(first, RotationTimer::Lead::HOLD_CLEAR_FEED, clearByCopy, nullptr,
                                                          [&](Stream& stream) { operand.copyFromAsync(spare, stream); }));
        }
        // Last: the contest's fill (its operands' value) leaves the operand a constant.
        alone.as_contest_us =
            format("%.2f", timer.timeAsContest(first, clearByCopy, [&](Stream& stream) { operand.fill(0.25, stream); }));
        return alone;
    };
    const bool train = contains(modes, "train");
    const bool infer = contains(modes, "infer");
    const auto layerName = [](uint32_t rank) { return rank == 1 ? "conv1d" : rank == 2 ? "conv2d" : "conv3d"; };

    // The cases, by suite.
    std::vector<std::pair<std::string, Shape>> catalog;
    for (const std::string& suite : suites) {
        std::vector<Shape> shapes;
        if (suite == "production") {
            shapes = kShapes;
        } else if (suite == "sweep") {
            shapes = sweepShapes();
        } else if (suite == "random") {
            shapes = randomShapes(random_count, seed);
        } else if (suite == "large") {
            shapes = largeFilterShapes();
        } else {
            std::fprintf(stderr, "unknown suite %s\n", suite.c_str());
            return 2;
        }
        for (Shape& shape : shapes) {
            if (network_input) shape.input_gradient = false;
            catalog.emplace_back(suite, std::move(shape));
        }
    }

    // The copy curve, over the forward and backward bytes of the selected cases.
    std::vector<const std::pair<std::string, Shape>*> selected;
    uint64_t min_moved = ~0ULL, max_moved = 0;
    for (const auto& entry : catalog) {
        const Shape& shape = entry.second;
        if (!contains(layers, layerName(shape.rank))) continue;
        if (!only_cases.empty() && !contains(only_cases, shape.name)) continue;
        if (depthwise_only && !(shape.groups == shape.c_in && shape.c_in == shape.c_out)) continue;
        selected.push_back(&entry);
        for (DataType dtype : dtypes) {
            const uint64_t eb = elementBytes(dtype);
            const uint64_t x = shape.n * shape.c_in * product(shape.size) * eb;
            const uint64_t w = shape.c_out * (shape.c_in / shape.groups) * product(shape.filter) * eb;
            const uint64_t y = shape.n * shape.c_out * product(outputSize(shape)) * eb;
            min_moved = std::min(min_moved, x + w + y);
            max_moved = std::max(max_moved, 2 * x + y + 2 * w);
        }
    }
    if (selected.empty()) {
        std::fprintf(stderr, "no cases selected\n");
        return 2;
    }
    if (forward_as_dgrad) {
        try {
            Stream probe_stream(gpu);
            runForwardAsBackwardData(selected, dtypes, probe_stream);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "--forward-as-dgrad: %s\n", e.what());
            return 1;
        }
        return 0;
    }
    const TensorPlacement gpu_placement(TensorPlacement::MemDevices::GPU, gpu);
    const uint64_t ring_bytes = std::max<uint64_t>(512 * Cold::MiB, 2 * Cold::Ring::span(max_moved / 2) + 256);
    Cold::CopyCurve copy_curve;
    {
        Cold::Ring copy_in(gpu_placement, ring_bytes), copy_out(gpu_placement, ring_bytes);
        uint64_t floor_moved = 4096;
        while (floor_moved * 2 <= min_moved) floor_moved *= 2;
        copy_curve = Cold::copyCurve(copy_in, copy_out, bench, std::max<uint64_t>(max_moved, 4096), interval_us, floor_moved);
    }
    std::printf("# l2_bytes=%llu samples=%d interval_us=%.0f max_instances=%llu\n", static_cast<unsigned long long>(l2_bytes), samples,
                interval_us, static_cast<unsigned long long>(max_instances));
    // Placement times are a kernel's first compile on a machine only with the driver's compute cache off
    // (CUDA_CACHE_DISABLE=1 in the environment; plans/Thor_Convolution_Performance_Log70).
    {
        const char* const cache_setting = std::getenv("CUDA_CACHE_DISABLE");
        std::printf("# compile_cache=%s\n", cache_setting != nullptr && std::string(cache_setting) == "1" ? "off" : "on");
    }
    {
        const auto kernelsName = [](Impl::DenseKernels kernels) {
            return kernels == Impl::DenseKernels::DENSE ? "dense" : kernels == Impl::DenseKernels::RAGGED ? "ragged" : "measured";
        };
        // "rule" where a switch is not set: the backward's own launch is not a share of the blocks, and its pass is
        // the kernel's choice.
        const auto orRule = [](const std::string& set) { return set.empty() ? std::string("rule") : set; };
        const auto shareName = [](std::optional<double> share) {
            char text[32] = "";
            if (share.has_value()) std::snprintf(text, sizeof(text), "%g", share.value());
            return std::string(text);
        };
        const auto stepsName = [](std::optional<uint32_t> steps) { return steps.has_value() ? std::to_string(steps.value()) : std::string(); };
        std::printf("# conv1d_dense_kernels forward=%s backward=%s forward_grid=%s backward_grid=%s backward_pass=%s\n",
                    kernelsName(Impl::denseForwardKernels()), kernelsName(Impl::denseBackwardKernels()),
                    orRule(shareName(Impl::denseForwardGridMultiple())).c_str(), orRule(shareName(Impl::denseBackwardGridMultiple())).c_str(),
                    orRule(stepsName(Impl::denseBackwardPassSteps())).c_str());
    }
    {
        std::string kernels;
        for (const std::string& name : convnd_kernels) kernels += (kernels.empty() ? "" : ",") + name;
        const Impl::ConvNdLayerKernels environment = Impl::convNdLayerKernels();
        std::printf("# convnd_layers environment=%s kernels=%s\n",
                    environment == Impl::ConvNdLayerKernels::CUDNN    ? "cudnn"
                    : environment == Impl::ConvNdLayerKernels::DIRECT ? "direct"
                    : environment == Impl::ConvNdLayerKernels::MIXED  ? "mixed"
                                                                      : "rule",
                    kernels.c_str());
        std::string mix;
        for (const std::string& name : ragged_mix) mix += (mix.empty() ? "" : ",") + name;
        const Impl::RaggedMixKernels mix_environment = Impl::raggedMixKernels();
        std::printf("# ragged_mix environment=%s kernels=%s\n",
                    mix_environment == Impl::RaggedMixKernels::GEMM ? "gemm" : "rule",
                    mix.c_str());
    }
    std::unordered_map<int, double> gemm_tflops;
    for (DataType dtype : dtypes) {
        gemm_tflops[static_cast<int>(dtype)] = gemmTflops(dtype, bench);
        std::printf("# gemm_tflops %s=%.1f\n", dtypeName(dtype), gemm_tflops[static_cast<int>(dtype)]);
    }

    out.row("path,layer,layout,case,dtype,activation,engine,lengths,n,c_in,size,c_out,filter,stride,dilation,groups,padding,active,"
            "fwd_us,fwd_warm_us,train_fwd_us,bwd_us,bwd_warm_us,step_us,fwd_tbps,bwd_tbps,copy_tbps,fwd_of_copy,bwd_of_copy,"
            "instances,rotation_mib,chained,hop_us,launches,fwd_stages,bwd_stages,input_gradient,gflop,fwd_tflops,bwd_tflops,"
            "gemm_tflops,fwd_roof_us,bwd_roof_us,fwd_of_roof,bwd_of_roof,regime,infer_place_ms,train_place_ms,fwd_stage_us,"
            "train_fwd_stage_us,bwd_stage_us,kernels,contested,infer_contest_us,train_fwd_contest_us,train_bwd_contest_us,"
            "fwd_host_us,train_fwd_host_us,bwd_host_us,hold_overruns,fwd_clear_write_us,fwd_clear_copy_us,bwd_clear_write_us,"
            "bwd_clear_copy_us,fwd_hold_copy_us,fwd_primed_us,fwd_fed_us,fwd_as_contest_us,bwd_hold_copy_us,bwd_primed_us,"
            "bwd_fed_us,bwd_as_contest_us,train_fwd_hold_copy_us,train_fwd_primed_us,train_fwd_after_bwd_us,bwd_after_fwd_us,"
            "train_fwd_as_contest_us");
    std::vector<std::string> summary;

    for (const auto* entry : selected) {
        const std::string& suite = entry->first;
        const Shape& shape = entry->second;
        for (const std::string& layout : layouts) {
            const bool ragged = layout == "ragged";
            // Ragged is conv1d's, and keeps each row's length: stride 1, causal or same padding.
            if (ragged && (shape.rank != 1 || shape.stride != 1 || shape.padding == Padding::VALID)) continue;
            const std::vector<std::string> mixes = ragged ? length_mixes : std::vector<std::string>{"-"};
            const std::vector<uint64_t> out_size = ragged ? shape.size : outputSize(shape);
            for (const std::string& mix : mixes) {
                std::vector<uint64_t> host_offsets;
                uint64_t active = 0;
                if (ragged) {
                    const std::vector<uint64_t> lengths = rowLengths(mix, shape.n, shape.size[0]);
                    host_offsets.assign(shape.n + 1, 0);
                    for (uint32_t b = 0; b < shape.n; ++b) host_offsets[b + 1] = host_offsets[b] + lengths[b];
                    active = host_offsets.back();
                } else {
                    active = static_cast<uint64_t>(shape.n) * product(out_size);
                }
                for (DataType dtype : dtypes) {
                    const uint64_t eb = elementBytes(dtype);
                    const uint64_t x_positions = ragged ? active : static_cast<uint64_t>(shape.n) * product(shape.size);
                    const uint64_t x_bytes = x_positions * shape.c_in * eb;
                    const uint64_t y_bytes = active * shape.c_out * eb;
                    const uint64_t w_bytes = shape.c_out * (shape.c_in / shape.groups) * product(shape.filter) * eb;
                    const uint64_t fwd_bytes = x_bytes + w_bytes + y_bytes;
                    // The backward reads x and dY and writes dW (and dX when the layer computes it); w is read for dX.
                    const uint64_t bwd_bytes = (shape.input_gradient ? 2 : 1) * x_bytes + y_bytes + 2 * w_bytes;
                    const double copy_us = copy_curve.us(static_cast<double>(fwd_bytes));
                    // The roof: the larger of the FLOP time at the GEMM's rate and the copy time of the bytes.
                    const double fwd_flop =
                        2.0 * static_cast<double>(active) * shape.c_out * (shape.c_in / shape.groups) * product(shape.filter);
                    const double bwd_flop = (shape.input_gradient ? 2.0 : 1.0) * fwd_flop;
                    const double peak = gemm_tflops.at(static_cast<int>(dtype));
                    const double fwd_flop_us = fwd_flop / (peak * 1e6);
                    const double fwd_roof_us = std::max(fwd_flop_us, copy_us);
                    const double bwd_roof_us = std::max(bwd_flop / (peak * 1e6), copy_curve.us(static_cast<double>(bwd_bytes)));
                    const char* regime = fwd_flop_us > copy_us ? "compute" : "memory";
                    const double copy_tbps = copy_us > 0.0 ? static_cast<double>(fwd_bytes) / (copy_us * 1e6) : 0.0;
                    // Instances: between two runs of one, the others move at least 3 x L2.
                    const uint64_t footprint = std::max<uint64_t>(bwd_bytes + y_bytes, 1);
                    const uint64_t instances = std::clamp<uint64_t>(1 + Cold::ceilDiv(3 * l2_bytes, footprint), 2, max_instances);

                    for (const std::string& activation : activations) {
                        // A conv2d or conv3d row runs once a --convnd-kernels choice whose answer is not an earlier one's:
                        // a run without a contest that was the direct kernels' is theirs by setting too, and one the
                        // rule or the direct setting left to cuDNN is a row the kernels do not take. The mix is not
                        // run on a depthwise row (cuDNN's forward is never the faster there) nor on one the kernels do
                        // not take; that the direct setting ran is no reason to skip it (through patch 2221 it was, so
                        // no mixed row was ever written). A conv1d row the setting does not reach (a ragged one, or
                        // the 1-d direct kernels': PlacedLayer::settable) runs once; a dense one it reaches as a conv2d
                        // row.
                        const bool depthwise = shape.groups == shape.c_in && shape.c_out == shape.c_in;
                        // A ragged mixing row (ragged, not depthwise: Convolution1d::usesMixingGemm) runs under each
                        // --ragged-mix choice in place of those: the rule's first, and then not the GEMMs' where
                        // the rule's row ran on them every way.
                        const bool mixing = ragged && !depthwise;
                        const std::vector<std::string>& choices = mixing ? ragged_mix : convnd_kernels;
                        bool ran_direct = false, uncovered = false, single = ragged && !mixing;
                        std::string mix_rule_engine;
                        for (size_t kernels_index = 0; kernels_index < choices.size(); ++kernels_index) {
                            const std::string& kernels = choices[kernels_index];
                            if (single && kernels_index > 0) continue;
                            bool settable = shape.rank != 1;  // a conv1d row's: its placed layer's
                            if (mixing) {
                                if (kernels == "gemm" && mix_rule_engine == "gemm_fold") continue;
                                Impl::setRaggedMixKernelsForTests(kernels == "gemm" ? Impl::RaggedMixKernels::GEMM : Impl::RaggedMixKernels::RULE);
                            } else {
                                if (kernels == "direct" && (ran_direct || uncovered)) continue;
                                if (kernels == "mixed" && (depthwise || uncovered)) continue;
                                if (kernels == "cudnn" && uncovered) continue;
                                Impl::setConvNdLayerKernelsForTests(kernels == "cudnn"    ? Impl::ConvNdLayerKernels::CUDNN
                                                                    : kernels == "direct" ? Impl::ConvNdLayerKernels::DIRECT
                                                                    : kernels == "mixed"  ? Impl::ConvNdLayerKernels::MIXED
                                                                                          : Impl::ConvNdLayerKernels::RULE);
                            }
                            try {
                                std::string infer_engine, train_engine;
                                bool contested = false;
                                std::string infer_contest_us = "-", train_fwd_contest_us = "-", train_bwd_contest_us = "-";
                                AloneTimings fwd_alone, bwd_alone;
                                std::string train_fwd_hold_copy_us = "-", train_fwd_primed_us = "-", train_fwd_after_bwd_us = "-",
                                            bwd_after_fwd_us = "-", train_fwd_as_contest_us = "-";
                                std::vector<std::string> contest_lines;
                                std::string fwd_stages = "-", bwd_stages = "-";
                                std::string fwd_stage_us = "-", train_fwd_stage_us = "-", bwd_stage_us = "-";
                                double infer_place_ms = 0.0, train_place_ms = 0.0;
                                const auto placeTimed = [&](bool inference, double& first_ms, std::string& fwd_contest_us, std::string* bwd_contest_us) {
                                    const uint64_t contests_before = Impl::convNdLayerContestsTimed();
                                    const auto start = std::chrono::steady_clock::now();
                                    PlacedLayer placed_layer = placeLayer(shape, ragged, dtype, activation, host_offsets, inference, bench);
                                    if (first_ms == 0.0) {
                                        first_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
                                    }
                                    // The contest this placement ran (a later instance's is the kept answer).
                                    if (Impl::convNdLayerContestsTimed() != contests_before) {
                                        const std::optional<Impl::ConvNdLayerContestResult> contest = Impl::lastConvNdLayerContest();
                                        if (contest.has_value()) {
                                            fwd_contest_us = format("%.2f|%.2f", contest->direct_forward_us, contest->cudnn_forward_us);
                                            if (bwd_contest_us != nullptr) {
                                                *bwd_contest_us = format("%.2f|%.2f", contest->direct_backward_us, contest->cudnn_backward_us);
                                            }
                                            const auto line = [&](const char* direction, const char* engine, const Impl::ConvNdLayerContestTiming& t) {
                                                std::string samples_us;
                                                for (const double us : t.samples_us) samples_us += (samples_us.empty() ? "" : " ") + format("%.1f", us);
                                                contest_lines.push_back(
                                                    format("# contest %s %s %s %s %s: us %s; host %.1f us; %u a sample; %u retaken; stages %s",
                                                           shape.name.c_str(), dtypeName(dtype), inference ? "inference" : "training", direction,
                                                           engine, samples_us.c_str(), t.host_us, t.launches_per_sample, t.retaken_samples,
                                                           t.stages.empty() ? "-" : t.stages.c_str()));
                                            };
                                            line("forward", "direct", contest->direct_forward_timing);
                                            line("forward", "cudnn", contest->cudnn_forward_timing);
                                            if (bwd_contest_us != nullptr) {
                                                line("backward", "direct", contest->direct_backward_timing);
                                                line("backward", "cudnn", contest->cudnn_backward_timing);
                                            }
                                        }
                                    }
                                    return placed_layer;
                                };
                                Timing fwd, train_fwd, bwd;
                                if (infer) try {
                                    std::vector<PlacedLayer> placed;
                                    std::vector<InstancePlan> plans;
                                    for (uint64_t i = 0; i < instances; ++i) {
                                        placed.push_back(placeTimed(/*inference=*/true, infer_place_ms, infer_contest_us, nullptr));
                                        const Impl::CustomLayer::StampedPlansForDiagnostics stamped =
                                            placed.back().layer->stampedPlansForDiagnostics(true);
                                        if (stamped.forward == nullptr) throw std::runtime_error("the inference forward plan is not stamped");
                                        plans.push_back({stamped.forward, {}});
                                    }
                                    fwd_stages = joinStages(*plans.front().plan);
                                    settable = placed.front().settable;
                                    infer_engine = settable ? engineOfStages(fwd_stages)
                                                   : mixing ? mixEngineOf(*plans.front().plan)
                                                            : placed.front().engine;
                                    contested = contested || placed.front().contested;
                                    fwd = timer.time(plans);
                                    if (stage_times) fwd_stage_us = stageTimes(timer, plans, fwd.cold_us);
                                    if (clear_from.has_value()) fwd_alone = timeAlone(plans, placed.front().layer->getFeatureInputs());
                                } catch (const std::exception& e) {
                                    throw std::runtime_error(std::string("inference: ") + e.what());
                                }
                                if (train) try {
                                    std::vector<PlacedLayer> placed;
                                    std::vector<InstancePlan> forwards, backwards;
                                    for (uint64_t i = 0; i < instances; ++i) {
                                        placed.push_back(placeTimed(/*inference=*/false, train_place_ms, train_fwd_contest_us, &train_bwd_contest_us));
                                        const Impl::CustomLayer::StampedPlansForDiagnostics stamped =
                                            placed.back().layer->stampedPlansForDiagnostics();
                                        if (stamped.forward == nullptr || stamped.backward == nullptr) {
                                            throw std::runtime_error("the training plans are not stamped");
                                        }
                                        forwards.push_back({stamped.forward, {}});
                                        backwards.push_back({stamped.backward, stamped.backward_runtime_scalars});
                                    }
                                    settable = placed.front().settable;
                                    train_engine = settable ? engineOfStages(joinStages(*forwards.front().plan))
                                                   : mixing ? mixEngineOf(*forwards.front().plan)
                                                            : placed.front().engine;
                                    contested = contested || placed.front().contested;
                                    train_fwd = timer.time(forwards);
                                    if (stage_times) train_fwd_stage_us = stageTimes(timer, forwards, train_fwd.cold_us);
                                    // The forwards again, so each backward reads values its own forward kept.
                                    for (InstancePlan& plan : forwards) {
                                        Stream s = plan.plan->stampingStream();
                                        plan.plan->runOn(s);
                                        s.synchronize();
                                    }
                                    bwd = timer.time(backwards);
                                    if (stage_times) {
                                        // Each stage reads values its own forward kept: run the forwards once more.
                                        for (InstancePlan& plan : forwards) {
                                            Stream s = plan.plan->stampingStream();
                                            plan.plan->runOn(s);
                                            s.synchronize();
                                        }
                                        bwd_stage_us = stageTimes(timer, backwards, bwd.cold_us);
                                    }
                                    // A backward reads what its own forward kept: nothing the clearing writes, and
                                    // its dY's own values where that is fed.
                                    if (clear_write.has_value() && forwards.size() > 1) {
                                        // A forward run again leaves what its backward reads as it was.
                                        const auto after = [&](const InstancePlan& plan, const InstancePlan* primer) {
                                            return format("%.2f", timer.timeAlone(plan,
                                                                                  primer == nullptr ? RotationTimer::Lead::HOLD_CLEAR
                                                                                                    : RotationTimer::Lead::HOLD_CLEAR_PRIME,
                                                                                  clearByCopy, primer));
                                        };
                                        train_fwd_hold_copy_us = after(forwards[0], nullptr);
                                        train_fwd_primed_us = after(forwards[0], &forwards[1]);
                                        train_fwd_after_bwd_us = after(forwards[0], &backwards[1]);
                                        bwd_after_fwd_us = after(backwards[0], &forwards[1]);
                                    }
                                    // After those: its last timing leaves the first instance's dY a constant.
                                    if (clear_from.has_value()) bwd_alone = timeAlone(backwards, placed.front().layer->getErrorInputs());
                                    // Last of the row: the training forward as the contest times it. Its fill leaves the
                                    // first instance's x a constant, and nothing after it reads what that forward keeps.
                                    if (clear_from.has_value()) {
                                        const std::vector<std::optional<Tensor>> feature_inputs = placed.front().layer->getFeatureInputs();
                                        if (!feature_inputs.empty() && feature_inputs.front().has_value()) {
                                            Tensor x = feature_inputs.front().value();
                                            train_fwd_as_contest_us = format(
                                                "%.2f", timer.timeAsContest(forwards.front(), clearByCopy, [&](Stream& stream) { x.fill(0.25, stream); }));
                                        }
                                    }
                                    if (fwd_stages == "-") fwd_stages = joinStages(*forwards.front().plan);
                                    bwd_stages = joinStages(*backwards.front().plan);
                                    // The backward's engine where it is not the forward's.
                                    if (settable && engineOfStages(bwd_stages) != train_engine) {
                                        train_engine += "+" + engineOfStages(bwd_stages);
                                    } else if (mixing && mixEngineOf(*backwards.front().plan) != train_engine) {
                                        train_engine += "+" + mixEngineOf(*backwards.front().plan);
                                    }
                                } catch (const std::exception& e) {
                                    throw std::runtime_error(std::string("training: ") + e.what());
                                }
                                // Inference's and training's where the two differ (a contest's choices, or the mix by setting).
                                const std::string engine = infer_engine.empty()   ? (train_engine.empty() ? std::string("-") : train_engine)
                                                           : train_engine.empty() || train_engine == infer_engine ? infer_engine
                                                                                                                  : infer_engine + "/" + train_engine;
                                if (!settable && !mixing) single = true;
                                if (mixing && kernels == "rule") mix_rule_engine = engine;
                                if (settable && !contested) {
                                    if (engine == "direct") {
                                        ran_direct = true;
                                    } else if (kernels != "cudnn" && kernels != "mixed") {
                                        uncovered = true;
                                    }
                                }
                            const double step_us = train ? train_fwd.cold_us + bwd.cold_us : 0.0;
                                const double fwd_tbps = fwd.cold_us > 0.0 ? static_cast<double>(fwd_bytes) / (fwd.cold_us * 1e6) : 0.0;
                                const double bwd_tbps = bwd.cold_us > 0.0 ? static_cast<double>(bwd_bytes) / (bwd.cold_us * 1e6) : 0.0;
                                const Timing& reported = infer ? fwd : bwd;
                                const double hop_us = std::max({fwd.hop_us, train_fwd.hop_us, bwd.hop_us});
                                const bool chained = fwd.chained || train_fwd.chained || bwd.chained;
                                const double fwd_tflops = fwd.cold_us > 0.0 ? fwd_flop / (fwd.cold_us * 1e6) : 0.0;
                                const double bwd_tflops = bwd.cold_us > 0.0 ? bwd_flop / (bwd.cold_us * 1e6) : 0.0;
                                const double fwd_of_roof = fwd.cold_us > 0.0 ? fwd_roof_us / fwd.cold_us : 0.0;
                                const double bwd_of_roof = bwd.cold_us > 0.0 ? bwd_roof_us / bwd.cold_us : 0.0;
                                out.row(format("%s,%s,%s,%s,%s,%s,%s,%s,%u,%llu,%s,%llu,%s,%u,%u,%u,%s,%llu,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,"
                                               "%.3f,%.3f,%.3f,%.3f,%.3f,%llu,%.0f,%d,%.3f,%llu,%s,%s,%d,%.4f,%.2f,%.2f,%.1f,%.3f,%.3f,%.3f,%.3f,%s,"
                                               "%.1f,%.1f,%s,%s,%s,%s,%d,%s,%s,%s,%.1f,%.1f,%.1f,%llu,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s",
                                               suite.c_str(), layerName(shape.rank), layout.c_str(), shape.name.c_str(), dtypeName(dtype), activation.c_str(),
                                               engine.c_str(), mix.c_str(), shape.n, static_cast<unsigned long long>(shape.c_in),
                                               joinDims(shape.size).c_str(), static_cast<unsigned long long>(shape.c_out),
                                               joinDims(shape.filter).c_str(), shape.stride, shape.dilation, shape.groups, paddingName(shape.padding),
                                               static_cast<unsigned long long>(active), fwd.cold_us, fwd.warm_us, train_fwd.cold_us, bwd.cold_us,
                                               bwd.warm_us, step_us, fwd_tbps, bwd_tbps, copy_tbps, copy_tbps > 0.0 ? fwd_tbps / copy_tbps : 0.0,
                                               copy_tbps > 0.0 ? bwd_tbps / copy_tbps : 0.0, static_cast<unsigned long long>(instances),
                                               static_cast<double>(instances * footprint) / static_cast<double>(Cold::MiB), chained ? 1 : 0, hop_us,
                                               static_cast<unsigned long long>(reported.launches), fwd_stages.c_str(), bwd_stages.c_str(),
                                               shape.input_gradient ? 1 : 0, fwd_flop / 1e9, fwd_tflops, bwd_tflops, peak, fwd_roof_us,
                                               bwd_roof_us, fwd_of_roof, bwd_of_roof, regime, infer_place_ms, train_place_ms,
                                               fwd_stage_us.c_str(), train_fwd_stage_us.c_str(), bwd_stage_us.c_str(),
                                               settable || mixing ? kernels.c_str() : "-", contested ? 1 : 0, infer_contest_us.c_str(),
                                               train_fwd_contest_us.c_str(), train_bwd_contest_us.c_str(), fwd.host_us, train_fwd.host_us,
                                               bwd.host_us,
                                               static_cast<unsigned long long>(fwd.hold_overruns + train_fwd.hold_overruns + bwd.hold_overruns),
                                               fwd_alone.clear_write_us.c_str(), fwd_alone.clear_copy_us.c_str(),
                                               bwd_alone.clear_write_us.c_str(), bwd_alone.clear_copy_us.c_str(),
                                               fwd_alone.hold_copy_us.c_str(), fwd_alone.primed_us.c_str(), fwd_alone.fed_us.c_str(),
                                               fwd_alone.as_contest_us.c_str(), bwd_alone.hold_copy_us.c_str(), bwd_alone.primed_us.c_str(),
                                               bwd_alone.fed_us.c_str(), bwd_alone.as_contest_us.c_str(), train_fwd_hold_copy_us.c_str(),
                                               train_fwd_primed_us.c_str(), train_fwd_after_bwd_us.c_str(), bwd_after_fwd_us.c_str(),
                                               train_fwd_as_contest_us.c_str()));
                                for (const std::string& contest_line : contest_lines) std::printf("%s\n", contest_line.c_str());
                                summary.push_back(format("%-6s %-6s %-40s %s %-4s %-9s %-7s %-7s: fwd %9.2f us %5.3f TB/s %6.1f TFLOPS "
                                                         "(%.2f of roof), bwd %9.2f us %5.3f TB/s %6.1f TFLOPS (%.2f), step %9.2f us",
                                                         layerName(shape.rank), layout.c_str(), shape.name.c_str(), dtypeName(dtype),
                                                         activation.c_str(), engine.c_str(), mix.c_str(), regime, fwd.cold_us, fwd_tbps,
                                                         fwd_tflops, fwd_of_roof, bwd.cold_us, bwd_tbps, bwd_tflops, bwd_of_roof, step_us));
                            } catch (const std::exception& e) {
                                std::string reason = e.what();
                                for (char& ch : reason) {
                                    if (ch == ',' || ch == '\n' || ch == '\r') ch = ';';
                                }
                                std::printf("# %s %s %s %s %s %s %s: %s\n", suite.c_str(), layerName(shape.rank), layout.c_str(), shape.name.c_str(),
                                            dtypeName(dtype), activation.c_str(), mix.c_str(), e.what());
                                out.row(format("%s,%s,%s,%s,%s,%s,error,%s,%u,%llu,%s,%llu,%s,%u,%u,%u,%s,0,,,,,,,,,,,,,,,,,%s,,%d,,,,,,,,,,,,,,,%s,,,,,,,,,,,,,,,,,,,,,,,,,",
                                               suite.c_str(), layerName(shape.rank), layout.c_str(), shape.name.c_str(), dtypeName(dtype), activation.c_str(),
                                               mix.c_str(), shape.n, static_cast<unsigned long long>(shape.c_in), joinDims(shape.size).c_str(),
                                               static_cast<unsigned long long>(shape.c_out), joinDims(shape.filter).c_str(), shape.stride,
                                               shape.dilation, shape.groups, paddingName(shape.padding), reason.c_str(),
                                               shape.input_gradient ? 1 : 0, settable || mixing ? kernels.c_str() : "-"));
                            }
                        }
                        Impl::setConvNdLayerKernelsForTests(std::nullopt);
                        Impl::setRaggedMixKernelsForTests(std::nullopt);
                    }
                }
            }
        }
    }

    std::printf("\nSummary\n");
    for (const std::string& line : summary) std::printf("%s\n", line.c_str());
    if (out.csv != nullptr) std::fclose(out.csv);
    return 0;
}

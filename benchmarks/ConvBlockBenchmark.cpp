// Convolution blocks as placed networks, and the dense convolutions' engines by themselves (plan F1 and F6's first
// measurement, plans/Thor_Convolution_FP8_Fusion_Plan_2026-12-20.md). Measures only.
//
// Blocks (default mode). Each block is a placed network in BF16, channels-last ([N, H, W, C]), as a model writes it
// today: NetworkInput -> a gradient rivet (so the block's first layer computes dX, as inside a model) -> the block ->
// MSE against labels of the block's output shape -> NetworkOutput "loss"; SGD (learning rate 1e-20, so repeated steps
// leave the weights as they were).
//   mobilenetv2  inverted residual, stride 1: 1x1 C -> 6C, BN, ReLU6; depthwise 3x3, BN, ReLU6; 1x1 6C -> C, BN; + x
//   convnext     depthwise 7x7 (bias); LayerNorm over C; 1x1 C -> 4C with GELU (fused in the layer); 1x1 4C -> C; + x
//                (ConvNeXt's per-channel layer scale is left out: Thor has no such layer, and it is one pointwise pass)
//   resnet50     bottleneck, stride 1: 1x1 4C -> C, BN, ReLU; 3x3 C -> C, BN, ReLU; 1x1 C -> 4C, BN; + x; ReLU
//   resnet50down the bottleneck that opens a stage (the stride on its 3x3, as torchvision's): 1x1 2C -> C, BN, ReLU; 3x3
//                C -> C at stride 2 with a zero all around, BN, ReLU; 1x1 C -> 4C, BN; + the shortcut, 1x1 2C -> 4C at
//                stride 2, BN; ReLU. --size is its input's: its output is half that. Not among the default blocks
// BatchNormalization follows the convolution as a layer of its own, with the activation after it in its kernels
// (BatchNormalization::Builder::activation; what Convolution2d::batchNormalization() builds); a convolution without BN
// behind it carries its activation. Convolutions in front of a BN have no bias. --bn-activation-layers runs each block
// with BN a second time with the activation as a layer of its own after the BN (the layout before patch 2403), train
// and infer and the layer table, for the comparison.
//
// Per block:
//   train_us, infer_us   the GPU's time a batch, the host out of it: a gate kernel holds the network's input streams
//                        while the host queues --batches batches (GPU-resident inputs, queue depth 4), then the GPU
//                        runs them back to back; from the gate's release to the last batch's end, over the batches. A
//                        training batch is the forward, the backward and SGD's update; inference the forward only (an
//                        inference-only placement of the same block without its loss, its output left on the GPU, and
//                        its batch normalizations folded into the convolutions in front of them, as a placement folds
//                        them: --fold measures that)
//   per layer            infer_fwd_us (inference placement), train_fwd_us, bwd_us (training placement): the layer's own
//                        stamped plans (CustomLayer::stampedPlansForDiagnostics), each --runs back-to-back runs between
//                        two events on its stamping stream, median of --samples. Warm: a layer's operands may sit in L2.
//                        share = (train_fwd_us + bwd_us) / train_us. "-" for a layer that runs its own kernels and stamps
//                        no plans (BatchNormalization). The layer whose output is the
//                        loss's predictions (each block's last) computes MSE's gradient inside its backward: its bwd_us
//                        is that gradient's pass, marked "[bwd includes MSE's gradient]"
//   other                the batch's time no plan accounts for: those layers, the rivet, the input, the loss where it
//                        stamps no plan, and the hand-offs between layers' streams
//   without the norm layers  the block placed again with its BatchNormalization or LayerNorm layers left out (each
//                        one's input passes on), train and infer; the difference is what the norms cost in the network
//
// Blocks in FP8 (--fp8; in place of the block's own rows). The block in BF16, then with fp8BlockScaling on its
// convolutions of one group: every pass left to cuDNN (which should be BF16's time), each pass on the faster engine as
// timed at placement, and FP8 wherever Thor's FP8 GEMMs cover it. Train and infer as above, the median of --placements
// placements and their range. "The faster" slower than "everywhere" by more than the ranges says that the placement's
// contest misjudged a pass.
//
// The batch-norm fold (--fold; in place of the block's own rows, for the blocks with BatchNormalization). An inference
// placement folds each BatchNormalization into the convolution in front of it (Convolution2d::foldsNextLayerAtInference:
// the convolution reads a filter and a bias with the normalization folded in and runs its activation; the
// normalization's layer launches nothing), so the block's infer_us above is the folded block's. Here its inference four
// ways: folded and apart (THOR_BATCHNORM_FOLD=0 while it is placed), each with the network's kernel fusion and without it
// (THOR_KERNEL_FUSION=0 while it is placed): a folded normalization no longer stands between the convolution's kernels
// and the next layer's, so some of what the fold gives comes through the fusion. The median of --placements placements
// and their range, and each one's ratio to "apart". Then every convolution's inference plan, folded and apart: its stages
// and its time by itself (as the layer table's infer_fwd; apart, the normalization's kernel is not in it). With --fp8
// the block's convolutions of one group have fp8BlockScaling, each pass on the faster engine as timed at placement.
//
// --census[=<csv>]: nothing is timed. Each block's launches that are still apart, and why (FusionCensus.h).
//
// Engines (--engines). A 1x1 stride-1 convolution on channels-last data is a GEMM on [N x H x W, C_in] with no copy.
// At each block's 1x1 shapes, four engines, each a placed training network as above (rivet, the layer, MSE, SGD), no
// bias, no activation:
//   conv2d       Convolution2d 1x1 on [N, H, W, C_in], as it runs today (its stages say which engine: cuDNN or Thor's own)
//   conv2d_fp8   the same layer with fp8BlockScaling (forward, dX and dW): each pass on the faster of cuDNN and Thor's FP8
//                GEMMs, timed when the layer is placed (Utilities/Expression/Fp8ConvolutionStage.h). Its stages say which
//                ("Fp8Convolution": the stores and the GEMM together), and "contest" what each engine took there (cold)
//   gemm_bf16    FullyConnected on [N x H x W, C_in] (cuBLASLt)
//   gemm_fp8     the same with fp8BlockScaling (forward, dX and dW block-scaled FP8). The layer quantizes its own input
//                (THOR_FP8_INPUT_COPIES=0 while it is placed), so its plans hold every store an FP8 GEMM needs; in a
//                network the layer in front would write the input's copies (F3)
// fwd_us, bwd_us: the training placement's plans, as above; then every stage of both plans timed by itself (its kind,
// what it computes, us). The backward's first FusedKernel is the loss's gradient (MSE's, fused into the layer's plan),
// the same in every engine: leave it out when comparing engines. A stage the plan runs beside another is timed alone,
// so stages can add up to more than the plan. An engine that refuses the shape prints why (the FP8 block store takes
// column counts that are multiples of 16 only, so C 24 is refused).
//
// resnet50's 3x3 C -> C runs in the same four engines (conv_3x3). As a GEMM it is [N x H x W, 9 C] x [9 C, C]: x's
// nine neighbours of a position side by side (the unfold's planes), which no layer of Thor makes for rank 2 yet. These
// GEMM engines are given planes that already lie in memory, so:
//   - their GEMMs are what an unfold engine's GEMMs would take, without the unfold: if they do not beat conv2d, no such
//     engine can;
//   - gemm_fp8's store of its input quantizes 9 C BF16 values a row into both block layouts, where an unfold writing FP8
//     itself would read C of them: it reads 9 times too much, so it is an upper bound on that unfold and not its cost;
//   - the dX GEMM writes 9 C values a row that a fold would have to add up; dX as an unfold of dY through the reversed
//     filter is the forward's GEMM again, so for that form read the forward's GEMM in dX's place.
// After a shape's engines, "room" compares what does the engine's work, stage by stage (the loss's gradient left out):
// conv2d's convolutions against the GEMMs alone, and what is left of conv2d's time for the stores (or the unfold) if
// FP8 is to break even; beside it, what the layer's own stores took.
//
// unfold_fp8 (the 3x3 only) is that engine whole, launch by launch, with no layer around it: x and dY from memory in
// BF16, the unfold that writes FP8 blocks itself (Utilities/Expression/Fp8UnfoldStoreSource.h), the filter's stores, and
// the FP8 GEMMs into BF16.
//   forward    filter -> FP8; x -> its planes along rows; GEMM
//   backward   mirrored filter -> FP8; dY -> its planes along rows and itself along columns; the GEMM of dX; x -> its
//              planes along columns; the GEMM of dW
// One tensor holds each set of planes in turn. Each unfold is two launches, its values and its scales, timed together.
// Each of these is timed by itself, warm, and then each direction and the step (forward and backward in turn) as a whole,
// which is what "against conv2d" compares: conv2d's convolutions, by themselves. The filter's mirroring is not timed as
// such: the mirrored filter here is a matrix of its own, whose store reads and writes the same bytes.
// The four ResNet-50 stages are --size=56 --channels=resnet50:64, 28 and 128, 14 and 256, 7 and 512.
// Channels in sixteens that are no thirty-twos (--channels=resnet50:144, mobilenetv2:80): conv2d_fp8 runs them, a 3x3's
// planes 16 zero columns a tap wider (Fp8UnfoldStoreSource.h); unfold_fp8, whose stores here are for thirty-twos, prints "-".
//
// resnet50down's engines are its two strided convolutions, conv_3x3 and shortcut_1x1 at stride 2 (rows: the output's
// positions). conv2d_fp8 may run the forward and dW on FP8 there, and dX is cuDNN's (Fp8Convolution.h). The GEMM engines
// are given the planes as they would lie, [N x H/2 x W/2, taps x C_in]. unfold_fp8 is then the forward and dW launch by
// launch: the filter's store, x's planes at the stride along rows, the GEMM; dY along columns, x's planes along columns,
// the GEMM. Its three opening blocks are --size=56 --channels=resnet50down:128, 28 and 256, 14 and 512.
//
// A 1x1 with a bias and no activation at inference (--bias-1x1; nothing else runs). A folded 1x1 with no activation
// behind its normalization (ResNet's expand, MobileNetV2's project) and ConvNeXt's second pointwise layer are this
// layer. On cuDNN its bias is a kernel of Thor's behind the convolution, a pass over the output; a GEMM takes the bias
// in cuBLASLt's rank-1 epilogue. Each as an inference placement of the one layer, NetworkInput -> the layer ->
// NetworkOutput left on the GPU:
//   conv2d       Convolution2d 1x1 with a bias on [N, H, W, C_in] (the plan a folded convolution runs)
//   gemm_bf16    FullyConnected with a bias on [N x H x W, C_in]
// plan: the layer's inference plan by itself (as the layer table's infer_fwd), and each of its stages by itself;
// network: the placement's gated time a batch. The median of --placements placements, the network's with its range.
//
// Grouped convolutions. Two more blocks, with everything above: resnext50, ResNeXt-50 32x4d's bottleneck (a 3x3 of width C
// in 32 groups between 1x1s, 2C in and out; widths 128, 256, 512, 1024 at 56, 28, 14, 7), and regnet, a RegNet's (width C
// in and out, its 3x3 in groups of --group-width channels; torchvision's X block, without squeeze-and-excitation; with
// --group-width=C/32 it is ResNeXt-101 32x8d's). torchvision's RegNets have group widths of 8, 16, 24, 48, 56, 112, 120,
// 128, 168 and 232 (regnet_y_8gf: 56, at widths 224, 448, 896, 2016), so the groups are of any count, not only powers of 2.
//
// --grouped (nothing else runs; --blocks defaults to resnext50,regnet): the engines at each listed block's grouped 3x3,
// each as --engines' rows are (a placed training network of the one layer, its plans by themselves, warm):
//   conv2d (cudnn)   Convolution2d with the layers' kernels set to cuDNN
//   conv2d (direct)  the same with them set to Thor's direct kernels (2 to 16 channels a group; where they do not cover
//                    the layer it is cuDNN's again, as the stages say)
//   conv2d (placed)  as a placement places it: the faster a direction, timed, where the direct kernels cover it
//   gemms_bf16       the convolution as one batched cuBLASLt GEMM over the groups, on planes that already lie in memory as
//                    [groups, N H W, 9 C/groups]: the forward, dW (planes^T dY) and dX's planes (dY W^T), each a plan of
//                    its own. No unfold and no fold: what the GEMMs alone take is the least an engine built on them can.
//                    The planes' bytes are printed for what the unfold and the fold would move.
//   gemm_bf16, gemm_fp8 (one group)  FullyConnected [N H W, 9 C/groups] -> C/groups, as --engines' GEMM rows: one group's
//                    GEMMs, and that times the groups (a GEMM a group, where the GPU and not the host is the limit). FP8
//                    takes block scales, so 9 C/groups and C/groups in sixteens; cuBLASLt has no batched form of it here.
// Then cuDNN's convolution three ways, each pass a graph of its own timed by Thor's plan contest (operands cold and
// rotating, as a stamped convolution's contest times them; CudnnChannelSliceConv2dProbe.h), so the three compare with
// each other and not with the rows above:
//   grouped              the layer's grouped convolution on its tensors
//   one group, packed    one group's dense convolution on tensors of its own, [N, H, W, C/groups]
//   one group, in place  the same convolution reading and writing the first C/groups channels of the layer's tensors where
//                        they lie (cuDNN is given the wide tensors' strides): whether cuDNN takes that, at what speed, and
//                        whether its results are the packed ones (the largest difference; the other channels must be left
//                        as they were)
// and each one-group row times the groups against the grouped row: what running the groups one by one would take on the
// GPU. The host's time to queue a run is printed beside each: with many groups it, not the GPU, may be the limit.
//
// Usage: thor_conv_block_benchmark [--blocks=mobilenetv2,convnext,resnet50] [--batch=64] [--size=56] [--bn-activation-layers] [--fp8] [--placements=5]
//            [--fold] [--bias-1x1] [--grouped] [--group-width=56]
//            [--channels=mobilenetv2:24,convnext:96,resnet50:64,resnet50down:128] [--engines] [--engines-only] [--batches=16]
//            [--runs=20] [--samples=7] [--norms] [--norms-only] [--bn-sweep] [--other-norms] [--profile=train|infer]
// --other-norms runs only RMSNorm, AdaptiveLayerNorm and InstanceNorm on Thor's kernels (what Thor's layers run), each
// beside Thor's LayerNorm or BatchNorm on the same bytes (namespace othernorms).
// --channels: each block's C (mobilenetv2 expands 6C, convnext 4C, resnet50's input and output are 4C, resnet50down's
// input is 2C and its output 4C).
// --engines adds the engine rows after the blocks; --engines-only runs them alone.
// --profile=train|infer: for nsys --capture-range=cudaProfilerApi. Each block's training (or inference) placement only,
// with its --batches gated batches between cudaProfilerStart and cudaProfilerStop and nothing else timed.
//
// Norms (--norms; --norms-only runs them alone). Batch normalization by itself at the blocks' BatchNormalization
// shapes ([batch, size, size, C] NHWC), in BF16 and FP16. cuDNN's: forward training, backward and forward inference in
// SPATIAL mode, forward training and backward in SPATIAL_PERSISTENT, and the Ex calls in SPATIAL_PERSISTENT (what the
// layer ran before patch 2399). Thor's kernels (BatchNormKernels.h, what the layer runs): the same three, alone, with
// an activation as the kernels' epilogue (ReLU6 and swish expressions; "(jit)" is no activation through the same JIT
// path), in the element form on the same data, and the differences from cuDNN's Ex results. us a call (warm)
// and TB/s from the bytes a call cannot avoid (x and y; x, dy and dx). --bn-sweep adds, in BF16, Thor's kernels under
// other partitions (slices of the channels of 1 to 32 packets; 1, 2 or 4 blocks an SM) and the inference forward with
// each row block's rows in order: what the plan's rule should choose at a shape.
// Then LayerNorm by itself at ConvNeXt's shape and three transformer-like ones, BF16: Thor's training and inference
// forward (LayerNormForward.h) and Thor's backward (PackedLayerNormBackwardKernel.h on every row), what the layer runs.

#include "DeepLearning/Api/Data/BatchFieldSource.h"
#include "DeepLearning/Api/Layers/Activations/Gelu.h"
#include "DeepLearning/Api/Layers/Activations/Relu.h"
#include "DeepLearning/Api/Layers/Activations/Relu6.h"
#include "DeepLearning/Api/Layers/Learning/Convolution2d.h"
#include "DeepLearning/Api/Layers/Learning/FullyConnected.h"
#include "DeepLearning/Api/Layers/Loss/MeanSquaredError.h"
#include "DeepLearning/Api/Layers/Utility/Add.h"
#include "DeepLearning/Api/Layers/Utility/BatchNormalization.h"
#include "DeepLearning/Api/Layers/Utility/LayerNorm.h"
#include "DeepLearning/Api/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Api/Layers/Utility/NetworkOutput.h"
#include "DeepLearning/Api/Network/Network.h"
#include "DeepLearning/Api/Network/PlacedNetwork.h"
#include "DeepLearning/Api/Network/StampedNetwork.h"
#include "DeepLearning/Api/Optimizers/Optimizer.h"
#include "DeepLearning/Api/Optimizers/Sgd.h"
#include "DeepLearning/Implementation/Layers/CustomLayer.h"
#include "DeepLearning/Implementation/Layers/TrainableLayer.h"
#include "DeepLearning/Implementation/Layers/Utility/NetworkInput.h"
#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Expression/BatchNormEpilogueKernels.h"
#include "Utilities/Expression/ConvNdLayerContest.h"
#include "Utilities/Expression/CudnnChannelSliceConv2dProbe.h"
#include "Utilities/Expression/DirectConvNdStage.h"
#include "Utilities/Expression/FusedEquation.h"
#include "Utilities/Expression/StampedEquation.h"
#include "Utilities/Expression/DirectConv1dEpilogue.h"
#include "Utilities/Expression/Expression.h"
#include "Utilities/Expression/Fp8BlockStore.h"
#include "Utilities/Expression/Fp8ConvolutionStage.h"
#include "Utilities/Expression/Fp8UnfoldStore.h"
#include "Utilities/Expression/PackedLayerNormBackwardKernel.h"
#include "Utilities/TensorOperations/DeepLearning/BatchNormKernels.h"
#include "Utilities/TensorOperations/DeepLearning/LayerNormForward.h"
#include "Utilities/TensorOperations/GpuMatrixMultiply/CublasMatrixMultiply.h"
#include "GatedBatchEnd.h"
#include "Utilities/Common/Event.h"
#include "Utilities/Common/Stream.h"
#include "benchmarks/FusionCensus.h"
#include "test/DeepLearning/Api/Helpers/GradientRivet.h"

#include "cuda_bf16.h"
#include "cuda_profiler_api.h"
#include "cuda_fp16.h"
#include "cudnn.h"
#include "cuda_runtime.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

// The gate kernel of SmallNetworkStepBenchmarkKernels.cu (linked into this target too).
cudaError_t launchSmallNetworkGateKernel(cudaStream_t stream, uint64_t holdNs);


namespace {

namespace Impl = ThorImplementation;
using Clock = std::chrono::steady_clock;

constexpr uint32_t kQueueDepth = 4;

void checkCuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
}

double microsBetween(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::micro>(b - a).count(); }

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

// A device BF16 tensor of the given dimensions (the batch dimension first), filled with a smooth pattern.
Impl::Tensor deviceBf16(const std::vector<uint64_t>& dimensions, uint64_t salt, float scale) {
    Impl::Tensor host(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU), Impl::TensorDescriptor(Impl::DataType::BF16, dimensions));
    __nv_bfloat16* p = host.getMemPtr<__nv_bfloat16>();
    for (uint64_t i = 0; i < host.getTotalNumElements(); ++i)
        p[i] = __float2bfloat16(scale * std::sin(0.37f * static_cast<float>(i % 100003) + 1.3f * static_cast<float>(salt)));
    Impl::Tensor device(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::GPU, 0), host.getDescriptor());
    Stream stream(0);
    device.copyFromAsync(host, stream);
    stream.synchronize();
    return device;
}

// A plan's time a run, us: `runs` back-to-back runs between two events on its stamping stream, median of `samples`.
// stage >= 0: that stage by itself (StampedExecutionPlan::runStageForDiagnostics).
double timePlan(const std::shared_ptr<Impl::StampedExecutionPlan>& plan,
                const std::unordered_map<std::string, float>& scalars,
                int runs,
                int samples,
                int stage = -1) {
    if (plan == nullptr)
        return std::nan("");
    Stream stream = plan->stampingStream();
    const auto runOnce = [&]() {
        if (stage >= 0)
            plan->runStageForDiagnostics(static_cast<size_t>(stage), stream, scalars);
        else if (scalars.empty())
            plan->runOn(stream);
        else
            plan->runOn(stream, scalars);
    };
    runOnce();
    stream.synchronize();
    std::vector<double> perRun;
    for (int s = 0; s < samples; ++s) {
        Event start = stream.putEvent(true);
        for (int r = 0; r < runs; ++r)
            runOnce();
        Event stop = stream.putEvent(true, true);
        perRun.push_back(1000.0 * stop.synchronizeAndReportElapsedTimeInMilliseconds(start) / runs);
    }
    return median(perRun);
}

std::string stagesOf(const std::shared_ptr<Impl::StampedExecutionPlan>& plan) {
    if (plan == nullptr)
        return "-";
    std::string out;
    for (const std::string& kind : plan->stageKindNames()) out += (out.empty() ? "" : ",") + kind;
    return out.empty() ? "(none)" : out;
}

std::string fmt(double us) {
    if (!std::isfinite(us))
        return "-";
    char text[32];
    std::snprintf(text, sizeof(text), "%.1f", us);
    return text;
}

// A placed network driven as the native queued runner drives it (PlacedNetwork::submitBatch into queue slots, inputs
// resident on the GPU), and its GPU time a batch behind a gate (SmallNetworkStepBenchmark's "gated").
class Runner {
   public:
    Runner(std::shared_ptr<Thor::PlacedNetwork> placed, std::map<std::string, Impl::Tensor> inputs, bool inference)
        : placed(std::move(placed)), inputs(std::move(inputs)), inference(inference) {
        const Impl::TensorPlacement gpu(Impl::TensorPlacement::MemDevices::GPU, 0);
        this->placed->preallocateOutputSlots(kQueueDepth);
        std::map<std::string, Thor::BatchFieldSourceDescription> sources;
        for (const auto& [name, tensor] : this->inputs) {
            (void)tensor;
            sources.emplace(name, Thor::BatchFieldSourceDescription::materialized(gpu));
        }
        this->placed->configureBatchInputSources(sources);
        this->placed->preallocateInputSlots(kQueueDepth);
        this->placed->synchronize();
        processingFinished.resize(kQueueDepth);
        outputReady.resize(kQueueDepth);
        busy.assign(kQueueDepth, false);
    }

    ~Runner() {
        try {
            drain();
        } catch (...) {
        }
    }

    void warm(uint32_t batches) {
        for (uint32_t i = 0; i < batches; ++i) {
            const uint32_t slot = static_cast<uint32_t>(next % kQueueDepth);
            waitSlot(slot);
            submit(slot);
        }
        drain();
    }

    // The GPU's time a batch, us; nullopt when the gate opened before the host had queued the batches (four tries,
    // each with a longer hold or fewer batches).
    std::optional<double> gated(uint32_t batches) {
        lastGatedBatches = 0;
        double holdUs = 20000.0 + 400.0 * batches;
        for (int attempt = 0; attempt < 4; ++attempt) {
            drain();
            Impl::StampedNetwork& stamp = placed->getStampedNetwork(0);
            std::vector<std::shared_ptr<Impl::NetworkInput>> networkInputs = stamp.getInputs();
            if (networkInputs.empty())
                throw std::runtime_error("the stamp has no inputs");
            Stream gateStream(0);
            Event start(0, /*enableTiming=*/true);
            checkCuda(launchSmallNetworkGateKernel(gateStream, static_cast<uint64_t>(holdUs * 1000.0)), "gate");
            start.record(gateStream);
            for (const std::shared_ptr<Impl::NetworkInput>& input : networkInputs) input->getStream().waitEvent(start);
            for (uint32_t i = 0; i < batches; ++i) submit(static_cast<uint32_t>(next % kQueueDepth));
            const bool gateStillHeld = cudaEventQuery(static_cast<cudaEvent_t>(start)) == cudaErrorNotReady;
            // The last batch's end: its processing and its outputs, on their own streams (GatedBatchEnd.h).
            std::vector<Event> ends = GatedBatchEnd::record(stamp);
            const float ms = GatedBatchEnd::elapsedToLast(start, ends);
            drain();
            if (gateStillHeld) {
                lastGatedBatches = batches;
                return 1000.0 * ms / batches;
            }
            holdUs = std::min(holdUs * 4.0, 4.0e6);
            batches = std::max<uint32_t>(4, batches / 2);
        }
        return std::nullopt;
    }

   private:
    void submit(uint32_t slot) {
        if (!inference)
            Thor::Optimizer::updateHyperParameters(placed.get(), /*epoch=*/0, next, /*batchesPerEpoch=*/1ULL << 40);
        ::Batch batch;
        for (const auto& [name, tensor] : inputs) batch.insert(name, tensor);
        std::map<std::string, Impl::Tensor> outputs;
        outputReady[slot].clear();
        (void)placed->submitBatch(0,
                                  batch,
                                  outputs,
                                  outputReady[slot],
                                  inference,
                                  &processingFinished[slot],
                                  /*waitForOutputsOnProcessingStream=*/false,
                                  /*submitTiming=*/nullptr,
                                  slot);
        busy[slot] = true;
        ++next;
    }

    void waitSlot(uint32_t slot) {
        if (!busy[slot])
            return;
        processingFinished[slot].synchronize();
        for (auto& [name, event] : outputReady[slot]) {
            (void)name;
            event.synchronize();
        }
        busy[slot] = false;
    }

    void drain() {
        for (uint32_t slot = 0; slot < busy.size(); ++slot) waitSlot(slot);
    }

    std::shared_ptr<Thor::PlacedNetwork> placed;
    std::map<std::string, Impl::Tensor> inputs;
    bool inference;
    std::vector<Event> processingFinished;
    std::vector<std::map<std::string, Event>> outputReady;
    std::vector<bool> busy;
    uint64_t next = 0;

   public:
    uint32_t lastGatedBatches = 0;  // the batches the last successful gated() timed
};

// ---------------------------------------------------------------------------------------------------------------------
// Blocks

struct BlockLayer {
    std::string name;
    uint64_t id;
    Thor::Tensor output;
};

struct BuiltBlock {
    std::unique_ptr<Thor::Network> network;
    std::vector<BlockLayer> layers;
    std::vector<uint64_t> inputDims;   // [H, W, C_in]
    std::vector<uint64_t> outputDims;  // [H, W, C_out]
};

struct BlockSpec {
    std::string kind;
    uint64_t batch;
    uint64_t size;
    uint64_t channels;
    bool bnActivationLayers = false;  // the activation after a BN as a layer of its own, not in the BN's kernels
    bool fp8 = false;                 // the convolutions of one group with fp8BlockScaling
    uint64_t groupWidth = 56;         // regnet: the channels a group of its 3x3
};

// The groups of a block's grouped 3x3: ResNeXt's 32, a RegNet's width over its group width.
uint64_t blockGroups(const std::string& kind, uint64_t channels, uint64_t groupWidth) {
    if (kind == "resnext50") {
        if (channels % 32 != 0)
            throw std::invalid_argument("resnext50's width is a multiple of its 32 groups, not " + std::to_string(channels));
        return 32;
    }
    if (kind == "regnet") {
        if (groupWidth == 0 || channels % groupWidth != 0)
            throw std::invalid_argument("regnet's width " + std::to_string(channels) + " is no multiple of --group-width=" + std::to_string(groupWidth));
        return channels / groupWidth;
    }
    return 1;
}

class BlockBuilder {
   public:
    BlockBuilder(Thor::Network& network, std::vector<BlockLayer>& layers, bool withNorms, bool bnActivationLayers, bool fp8)
        : network(network), layers(layers), withNorms(withNorms), bnActivationLayers(bnActivationLayers), fp8(fp8) {}

    // stride above 1: half the filter's side of zeros all around (torchvision's padding), not samePadding's.
    Thor::Tensor conv(const std::string& name,
                      Thor::Tensor in,
                      uint32_t cOut,
                      uint32_t filter,
                      uint32_t groups,
                      bool bias,
                      std::shared_ptr<Thor::Activation> activation = nullptr,
                      uint32_t stride = 1) {
        Thor::Convolution2d::Builder builder;
        builder.network(network)
            .featureInput(in)
            .numOutputChannels(cOut)
            .filterHeight(filter)
            .filterWidth(filter)
            .groups(groups)
            .verticalStride(stride)
            .horizontalStride(stride)
            .hasBias(bias);
        if (stride == 1)
            builder.samePadding();
        else
            builder.padding(filter / 2, filter / 2, filter / 2, filter / 2);
        if (fp8 && groups == 1)
            builder.fp8BlockScaling(Impl::Expression::Fp8MatmulRecipe{.forward = true, .lhs_gradient = true, .rhs_gradient = true});
        if (activation != nullptr)
            builder.activation(activation);
        else
            builder.noActivation();
        Thor::Convolution2d layer = builder.build();
        layers.push_back({name, layer.getId(), layer.getFeatureOutput().value()});
        return layers.back().output;
    }

    // Without norms (the ablation), a normalization layer is left out and its input passes on.
    Thor::Tensor batchNorm(const std::string& name, Thor::Tensor in) {
        if (!withNorms)
            return in;
        Thor::BatchNormalization layer = Thor::BatchNormalization::Builder().network(network).featureInput(in).build();
        layers.push_back({name, layer.getId(), layer.getFeatureOutput().value()});
        return layers.back().output;
    }

    // A BatchNormalization and the activation after it: one layer, the activation in the BN's kernels ("bn+act" in the
    // table); with bnActivationLayers, or without norms (the ablation), the activation as a layer of its own.
    Thor::Tensor batchNormActivation(const std::string& bnName, const std::string& activationName, Thor::Tensor in,
                                     Thor::Activation::Builder&& builder) {
        if (!withNorms)
            return activation(activationName, in, std::move(builder));
        if (bnActivationLayers)
            return activation(activationName, batchNorm(bnName, in), std::move(builder));
        Thor::BatchNormalization layer =
            Thor::BatchNormalization::Builder().network(network).featureInput(in).activation(builder.build()).build();
        layers.push_back({bnName + "+" + activationName.substr(activationName.rfind('_') + 1), layer.getId(), layer.getFeatureOutput().value()});
        return layers.back().output;
    }

    Thor::Tensor activation(const std::string& name, Thor::Tensor in, Thor::Activation::Builder&& builder) {
        std::shared_ptr<Thor::Activation> layer = builder.network(network).featureInput(in).build();
        layers.push_back({name, layer->getId(), layer->getFeatureOutput().value()});
        return layers.back().output;
    }

    Thor::Tensor layerNorm(const std::string& name, Thor::Tensor in, uint64_t channels) {
        if (!withNorms)
            return in;
        Thor::LayerNorm layer = Thor::LayerNorm::Builder().network(network).featureInput(in).normalizedShape({channels}).build();
        layers.push_back({name, layer.getId(), layer.getFeatureOutput().value()});
        return layers.back().output;
    }

    Thor::Tensor add(const std::string& name, Thor::Tensor left, Thor::Tensor right) {
        Thor::Add layer = Thor::Add::Builder().network(network).left(left).right(right).build();
        layers.push_back({name, layer.getId(), layer.getFeatureOutput().value()});
        return layers.back().output;
    }

   private:
    Thor::Network& network;
    std::vector<BlockLayer>& layers;
    bool withNorms;
    bool bnActivationLayers;
    bool fp8;
};

// The block's input and output channels.
std::pair<uint64_t, uint64_t> blockChannels(const BlockSpec& spec) {
    if (spec.kind == "resnet50")
        return {4 * spec.channels, 4 * spec.channels};
    if (spec.kind == "resnet50down")
        return {2 * spec.channels, 4 * spec.channels};
    if (spec.kind == "resnext50")
        return {2 * spec.channels, 2 * spec.channels};
    return {spec.channels, spec.channels};
}

// The size of a strided convolution's output with half its filter's side of zeros all around.
uint64_t stridedSize(uint64_t size, uint64_t filter, uint64_t stride) { return (size + 2 * (filter / 2) - filter) / stride + 1; }

BuiltBlock buildBlock(const BlockSpec& spec, bool inference, bool withNorms = true) {
    const Impl::DataType bf16 = Impl::DataType::BF16;
    BuiltBlock built;
    built.network = std::make_unique<Thor::Network>("conv_block_" + spec.kind + (inference ? "_infer" : "_train") + (withNorms ? "" : "_no_norms") +
                                                    (spec.bnActivationLayers ? "_bn_activation_layers" : "") + (spec.fp8 ? "_fp8" : ""));
    Thor::Network& network = *built.network;
    const auto [cIn, cOut] = blockChannels(spec);
    const uint64_t outSize = spec.kind == "resnet50down" ? stridedSize(spec.size, 3, 2) : spec.size;
    built.inputDims = {spec.size, spec.size, cIn};
    built.outputDims = {outSize, outSize, cOut};

    Thor::NetworkInput features = Thor::NetworkInput::Builder().network(network).name("features").dimensions(built.inputDims).dataType(bf16).build();
    Thor::Tensor x = features.getFeatureOutput().value();
    if (!inference)
        x = Thor::GradientRivet::Builder().network(network).tensor(x).build().getFeatureOutput().value();

    BlockBuilder b(network, built.layers, withNorms, spec.bnActivationLayers, spec.fp8);
    const uint32_t c = static_cast<uint32_t>(spec.channels);
    Thor::Tensor y;
    if (spec.kind == "mobilenetv2") {
        const uint32_t e = 6 * c;
        Thor::Tensor h = b.conv("expand_1x1", x, e, 1, 1, false);
        h = b.batchNormActivation("expand_bn", "expand_relu6", h, Thor::Relu6::Builder());
        h = b.conv("dw_3x3", h, e, 3, e, false);
        h = b.batchNormActivation("dw_bn", "dw_relu6", h, Thor::Relu6::Builder());
        h = b.conv("project_1x1", h, c, 1, 1, false);
        h = b.batchNorm("project_bn", h);
        y = b.add("residual_add", h, x);
    } else if (spec.kind == "convnext") {
        Thor::Tensor h = b.conv("dw_7x7", x, c, 7, c, true);
        h = b.layerNorm("layer_norm", h, c);
        h = b.conv("pw1_1x1_gelu", h, 4 * c, 1, 1, true, Thor::Gelu::Builder().build());
        h = b.conv("pw2_1x1", h, c, 1, 1, true);
        y = b.add("residual_add", h, x);
    } else if (spec.kind == "resnet50") {
        Thor::Tensor h = b.conv("reduce_1x1", x, c, 1, 1, false);
        h = b.batchNormActivation("reduce_bn", "reduce_relu", h, Thor::Relu::Builder());
        h = b.conv("conv_3x3", h, c, 3, 1, false);
        h = b.batchNormActivation("conv_bn", "conv_relu", h, Thor::Relu::Builder());
        h = b.conv("expand_1x1", h, 4 * c, 1, 1, false);
        h = b.batchNorm("expand_bn", h);
        h = b.add("residual_add", h, x);
        y = b.activation("out_relu", h, Thor::Relu::Builder());
    } else if (spec.kind == "resnet50down") {
        Thor::Tensor h = b.conv("reduce_1x1", x, c, 1, 1, false);
        h = b.batchNormActivation("reduce_bn", "reduce_relu", h, Thor::Relu::Builder());
        h = b.conv("conv_3x3", h, c, 3, 1, false, nullptr, 2);
        h = b.batchNormActivation("conv_bn", "conv_relu", h, Thor::Relu::Builder());
        h = b.conv("expand_1x1", h, 4 * c, 1, 1, false);
        h = b.batchNorm("expand_bn", h);
        Thor::Tensor shortcut = b.conv("shortcut_1x1", x, 4 * c, 1, 1, false, nullptr, 2);
        shortcut = b.batchNorm("shortcut_bn", shortcut);
        h = b.add("residual_add", h, shortcut);
        y = b.activation("out_relu", h, Thor::Relu::Builder());
    } else if (spec.kind == "resnext50" || spec.kind == "regnet") {
        // ResNeXt-50 32x4d's bottleneck (width c, 2c in and out) and a RegNet's (width c in and out).
        const uint32_t groups = static_cast<uint32_t>(blockGroups(spec.kind, spec.channels, spec.groupWidth));
        Thor::Tensor h = b.conv("in_1x1", x, c, 1, 1, false);
        h = b.batchNormActivation("in_bn", "in_relu", h, Thor::Relu::Builder());
        h = b.conv("group_3x3", h, c, 3, groups, false);
        h = b.batchNormActivation("group_bn", "group_relu", h, Thor::Relu::Builder());
        h = b.conv("out_1x1", h, static_cast<uint32_t>(cOut), 1, 1, false);
        h = b.batchNorm("out_bn", h);
        h = b.add("residual_add", h, x);
        y = b.activation("out_relu", h, Thor::Relu::Builder());
    } else {
        throw std::invalid_argument("unknown block '" + spec.kind + "' (mobilenetv2, convnext, resnet50, resnet50down, resnext50, regnet)");
    }

    if (inference) {
        Thor::NetworkOutput::Builder().network(network).name("output").inputTensor(y).dataType(bf16).build();
    } else {
        Thor::NetworkInput labels = Thor::NetworkInput::Builder().network(network).name("labels").dimensions(built.outputDims).dataType(bf16).build();
        Thor::MSE loss = Thor::MSE::Builder()
                             .network(network)
                             .predictions(y)
                             .labels(labels.getFeatureOutput().value())
                             .build();
        Thor::NetworkOutput::Builder().network(network).name("loss").inputTensor(loss.getLoss()).dataType(Impl::DataType::FP32).build();
        (void)Thor::Sgd::Builder().network(network).initialLearningRate(1.0e-20f).decay(0.0f).momentum(0.0f).build();
    }
    return built;
}

std::vector<uint64_t> withBatch(uint64_t batch, const std::vector<uint64_t>& dims) {
    std::vector<uint64_t> out{batch};
    out.insert(out.end(), dims.begin(), dims.end());
    return out;
}

// The stamped physical layer of an API layer id; nullptr when the network stamped none for it.
std::shared_ptr<Impl::Layer> physicalOf(const std::shared_ptr<Thor::PlacedNetwork>& placed, uint64_t id) {
    try {
        return placed->getStampedNetwork(0).getPhysicalLayerFromApiLayer(id);
    } catch (const std::exception&) {
        return nullptr;
    }
}

std::shared_ptr<Impl::CustomLayer> customLayerOf(const std::shared_ptr<Thor::PlacedNetwork>& placed, uint64_t id) {
    return std::dynamic_pointer_cast<Impl::CustomLayer>(physicalOf(placed, id));
}

struct Options {
    std::vector<std::string> blocks = {"mobilenetv2", "convnext", "resnet50"};
    std::map<std::string, uint64_t> channels = {{"mobilenetv2", 24}, {"convnext", 96},  {"resnet50", 64},
                                                {"resnet50down", 128}, {"resnext50", 128}, {"regnet", 224}};
    uint64_t groupWidth = 56;  // regnet: the channels a group of its 3x3
    bool grouped = false;  // the engines at each listed block's grouped 3x3; nothing else (runGrouped)
    uint64_t batch = 64;
    uint64_t size = 56;
    bool engines = false;
    bool enginesOnly = false;
    bool norms = false;
    bool normsOnly = false;
    bool bnSweep = false;  // with the norms: Thor's batch normalization under other partitions (BatchNormKernelTuning)
    bool bnActivationLayers = false;  // each block with BN again, its activations as layers of their own
    bool fp8 = false;  // each block again with its convolutions' FP8 (runBlockFp8)
    bool fold = false;  // each block's inference with its batch normalizations folded and apart (runBlockFold)
    bool bias1x1 = false;  // each block's 1x1 with a bias and no activation, on cuDNN and on a GEMM; nothing else (runBias1x1)
    int placements = 5;
    bool otherNorms = false;  // RMSNorm, AdaptiveLayerNorm and InstanceNorm on cuDNN beside Thor's kernels; nothing else
    bool census = false;  // --census: what fusing leaves apart in each block (FusionCensus.h); nothing is timed
    std::string censusCsv;
    std::string profile;  // "train" or "infer": only that placement of each block, its gated batches inside cudaProfilerStart/Stop
    uint32_t batches = 16;
    int runs = 20;
    int samples = 7;
};

struct PlacedBlock {
    BuiltBlock built;
    std::shared_ptr<Thor::PlacedNetwork> placed;
    std::optional<double> us;  // gated GPU time a batch
};

// Builds, places and times one placement of a block (training: forward, backward and SGD; inference: the forward).
PlacedBlock placeAndTime(const Options& o, const BlockSpec& spec, bool inference, bool withNorms) {
    PlacedBlock block;
    block.built = buildBlock(spec, inference, withNorms);
    // An inference placement keeps its output on the GPU (networkOutputsOnGpu), as a block inside a model would; by
    // default a network's outputs are copied to the host, and that copy (100 MB at ResNet's output) would be timed.
    block.placed = block.built.network->place(
        static_cast<uint32_t>(spec.batch), inference, std::vector<int32_t>{0}, 1, /*networkOutputsOnGpu=*/inference);
    std::map<std::string, Impl::Tensor> inputs{{"features", deviceBf16(withBatch(spec.batch, block.built.inputDims), 1, 1.0f)}};
    if (!inference)
        inputs.emplace("labels", deviceBf16(withBatch(spec.batch, block.built.outputDims), 2, 0.5f));
    Runner runner(block.placed, std::move(inputs), inference);
    runner.warm(4);
    block.us = runner.gated(o.batches);
    return block;
}

// --census: every block, placed for training and for inference.
void runCensus(const Options& o) {
    FusionCensus census(o.censusCsv);
    for (const std::string& kind : o.blocks) {
        const BlockSpec spec{kind, o.batch, o.size, o.channels.at(kind), false, false, o.groupWidth};
        for (const bool inference : {false, true}) {
            const BuiltBlock built = buildBlock(spec, inference);
            census.add(kind + (inference ? ", inference" : ", training"),
                       built.network->place(static_cast<uint32_t>(spec.batch), inference, std::vector<int32_t>{0}, 1, /*networkOutputsOnGpu=*/inference),
                       inference);
        }
    }
    census.printReasons();
}

std::string usOrWhy(const std::optional<double>& us) { return us.has_value() ? fmt(us.value()) : "- (the gate opened early)"; }

// --profile=train|infer: one placement of each block, its gated batches (and nothing else) between cudaProfilerStart and
// cudaProfilerStop, for nsys --capture-range=cudaProfilerApi. Every kernel and copy of those batches is in the capture
// once a batch, plus the gate kernel once.
void runProfile(const Options& o, const std::string& kind) {
    const BlockSpec spec{kind, o.batch, o.size, o.channels.at(kind), false, false, o.groupWidth};
    const bool inference = o.profile == "infer";
    BuiltBlock built = buildBlock(spec, inference, /*withNorms=*/true);
    std::shared_ptr<Thor::PlacedNetwork> placed = built.network->place(
        static_cast<uint32_t>(spec.batch), inference, std::vector<int32_t>{0}, 1, /*networkOutputsOnGpu=*/inference);
    std::map<std::string, Impl::Tensor> inputs{{"features", deviceBf16(withBatch(spec.batch, built.inputDims), 1, 1.0f)}};
    if (!inference)
        inputs.emplace("labels", deviceBf16(withBatch(spec.batch, built.outputDims), 2, 0.5f));
    std::optional<double> us;
    uint32_t batches = 0;
    {
        Runner runner(placed, std::move(inputs), inference);
        runner.warm(4);
        checkCuda(cudaDeviceSynchronize(), "synchronize");
        checkCuda(cudaProfilerStart(), "cudaProfilerStart");
        us = runner.gated(o.batches);
        checkCuda(cudaDeviceSynchronize(), "synchronize");
        checkCuda(cudaProfilerStop(), "cudaProfilerStop");
        batches = runner.lastGatedBatches;
    }
    std::printf("profiled block %s, %s: %u batches captured, %s us a batch (a retry's batches are in the capture too)\n",
                kind.c_str(),
                o.profile.c_str(),
                batches,
                usOrWhy(us).c_str());
    std::fflush(stdout);
    placed.reset();
}

void runBlock(const Options& o, const std::string& kind, bool bnActivationLayers = false) {
    BlockSpec spec{kind, o.batch, o.size, o.channels.at(kind), false, false, o.groupWidth};
    spec.bnActivationLayers = bnActivationLayers;
    const auto [cIn, cOut] = blockChannels(spec);
    std::printf("\nblock %s%s: batch %lu, %lux%lu, C_in %lu, C_out %lu, BF16 channels-last\n",
                kind.c_str(),
                bnActivationLayers ? " (the activations after BN as layers of their own)" : "",
                spec.batch,
                spec.size,
                spec.size,
                cIn,
                cOut);

    PlacedBlock train = placeAndTime(o, spec, /*inference=*/false, /*withNorms=*/true);
    PlacedBlock infer = placeAndTime(o, spec, /*inference=*/true, /*withNorms=*/true);
    const std::optional<double> trainUs = train.us;
    const std::optional<double> inferUs = infer.us;

    std::printf("  train_us %s (a batch: forward, backward, SGD), infer_us %s (gated GPU time, %u batches)\n",
                usOrWhy(trainUs).c_str(),
                usOrWhy(inferUs).c_str(),
                o.batches);
    std::printf("  %-16s %10s %11s %9s %7s  %s\n", "layer", "infer_fwd", "train_fwd", "bwd", "share", "stages (train fwd | bwd)");
    double inferSum = 0.0, trainSum = 0.0;
    std::vector<std::string> unplanned;
    for (size_t i = 0; i < train.built.layers.size(); ++i) {
        const BlockLayer& layer = train.built.layers[i];
        const std::shared_ptr<Impl::Layer> tp = physicalOf(train.placed, layer.id);
        const std::shared_ptr<Impl::CustomLayer> t = std::dynamic_pointer_cast<Impl::CustomLayer>(tp);
        const std::shared_ptr<Impl::CustomLayer> n = customLayerOf(infer.placed, infer.built.layers[i].id);
        double fwd = std::nan(""), bwd = std::nan(""), inf = std::nan("");
        std::string stages;
        if (t != nullptr) {
            const Impl::CustomLayer::StampedPlansForDiagnostics plans = t->stampedPlansForDiagnostics();
            fwd = timePlan(plans.forward, {}, o.runs, o.samples);
            bwd = timePlan(plans.backward, plans.backward_runtime_scalars, o.runs, o.samples);
            stages = stagesOf(plans.forward) + " | " + stagesOf(plans.backward);
            // The loss's gradient is computed inside the backward of the layer whose output is the predictions.
            if (t->getNumFusedCustomLossGradients() != 0)
                stages = "[bwd includes MSE's gradient] " + stages;
            if (std::isfinite(fwd))
                trainSum += fwd;
            if (std::isfinite(bwd))
                trainSum += bwd;
        } else if (tp != nullptr) {
            const std::shared_ptr<Impl::TrainableLayer> trainable = std::dynamic_pointer_cast<Impl::TrainableLayer>(tp);
            const std::string type = trainable != nullptr ? trainable->getLayerType() : tp->getType();
            stages = "- (" + type + ": its own kernels, no stamped plans; in other)";
            unplanned.push_back(type);
        } else {
            stages = "- (no stamped layer found for it)";
        }
        if (n != nullptr) {
            inf = timePlan(n->stampedPlansForDiagnostics(/*evaluation=*/true).forward, {}, o.runs, o.samples);
            if (std::isfinite(inf))
                inferSum += inf;
        }
        std::string share = "-";
        if (trainUs.has_value() && (std::isfinite(fwd) || std::isfinite(bwd))) {
            char text[16];
            std::snprintf(text,
                          sizeof(text),
                          "%.1f%%",
                          100.0 * ((std::isfinite(fwd) ? fwd : 0.0) + (std::isfinite(bwd) ? bwd : 0.0)) / trainUs.value());
            share = text;
        }
        std::printf("  %-16s %10s %11s %9s %7s  %s\n",
                    layer.name.c_str(),
                    fmt(inf).c_str(),
                    fmt(fwd).c_str(),
                    fmt(bwd).c_str(),
                    share.c_str(),
                    stages.c_str());
    }
    std::printf("  %-16s %10s %11s %9s\n", "sum of plans", fmt(inferSum).c_str(), fmt(trainSum).c_str(), "");
    if (trainUs.has_value() && inferUs.has_value()) {
        std::string what;
        for (const std::string& type : unplanned)
            if (what.find(type) == std::string::npos)
                what += type + ", ";
        std::printf("  %-16s %10s %11s %9s %6.1f%%  (%sthe rivet, the loss, hand-offs)\n",
                    "other",
                    fmt(inferUs.value() - inferSum).c_str(),
                    fmt(trainUs.value() - trainSum).c_str(),
                    "",
                    100.0 * (trainUs.value() - trainSum) / trainUs.value(),
                    what.c_str());
    }
    std::fflush(stdout);

    // The ablation: the same block with its normalization layers left out (each one's input passes on). The difference
    // is what the normalizations cost in the network, hand-offs included.
    const bool hasNorms = std::any_of(train.built.layers.begin(), train.built.layers.end(), [](const BlockLayer& l) {
        return l.name.find("_bn") != std::string::npos || l.name.find("norm") != std::string::npos;
    });
    if (!hasNorms || bnActivationLayers)
        return;  // the layout's ablation is the same block without its norms: measured once
    // Release the measured placements first (the placement before its network).
    train.placed.reset();
    train.built.network.reset();
    infer.placed.reset();
    infer.built.network.reset();
    const std::optional<double> trainNoNormsUs = placeAndTime(o, spec, /*inference=*/false, /*withNorms=*/false).us;
    const std::optional<double> inferNoNormsUs = placeAndTime(o, spec, /*inference=*/true, /*withNorms=*/false).us;
    const auto difference = [](const std::optional<double>& with, const std::optional<double>& without) -> std::string {
        if (!with.has_value() || !without.has_value())
            return "-";
        char text[64];
        std::snprintf(text, sizeof(text), "%.1f us, %.1f%%", with.value() - without.value(), 100.0 * (with.value() - without.value()) / with.value());
        return text;
    };
    std::printf("  without the norm layers: train_us %s (norms %s), infer_us %s (norms %s)\n",
                usOrWhy(trainNoNormsUs).c_str(),
                difference(trainUs, trainNoNormsUs).c_str(),
                usOrWhy(inferNoNormsUs).c_str(),
                difference(inferUs, inferNoNormsUs).c_str());
    std::fflush(stdout);
}

// The block in BF16, and with fp8BlockScaling on its convolutions of one group: with every pass left to cuDNN, with each on
// the engine that was the faster when it was placed, and with FP8 wherever it covers a pass. Only the network's own time is
// compared; the convolutions' stages say what each pass ran on. The rows are placed in turn, --placements times over, and a
// row's time is its placements' median: two placements of one network differ by a few percent.
void runBlockFp8(const Options& o, const std::string& kind) {
    BlockSpec spec{kind, o.batch, o.size, o.channels.at(kind), false, false, o.groupWidth};
    std::printf("\nblock %s, FP8 on its convolutions: batch %lu, %lux%lu, C %lu; us a batch (gated GPU time, %u batches), the median of %d placements\n",
                kind.c_str(), spec.batch, spec.size, spec.size, spec.channels, o.batches, o.placements);
    struct Row {
        std::string name;
        std::optional<Impl::Fp8ConvolutionEngines> engines;
        std::vector<double> train, infer;
        std::vector<std::string> stages;
        std::string failure;
    };
    std::vector<Row> rows;
    rows.push_back({"bf16", std::nullopt, {}, {}, {}, {}});
    rows.push_back({"fp8, all cuDNN's", Impl::Fp8ConvolutionEngines::CUDNN, {}, {}, {}, {}});
    rows.push_back({"fp8, the faster", Impl::Fp8ConvolutionEngines::TIMED, {}, {}, {}, {}});
    rows.push_back({"fp8, everywhere", Impl::Fp8ConvolutionEngines::FP8, {}, {}, {}, {}});
    for (int placement = 0; placement < o.placements; ++placement) {
        for (size_t turn = 0; turn < rows.size(); ++turn) {
            Row& row = rows[(turn + static_cast<size_t>(placement)) % rows.size()];
            if (!row.failure.empty())
                continue;
            spec.fp8 = row.engines.has_value();
            std::optional<Impl::ScopedFp8ConvolutionEnginesForTests> scoped;
            if (row.engines.has_value())
                scoped.emplace(row.engines.value());
            try {
                {
                    const PlacedBlock train = placeAndTime(o, spec, /*inference=*/false, /*withNorms=*/true);
                    if (train.us.has_value())
                        row.train.push_back(train.us.value());
                    if (row.stages.empty()) {
                        for (const BlockLayer& layer : train.built.layers) {
                            const std::shared_ptr<Impl::CustomLayer> t = customLayerOf(train.placed, layer.id);
                            if (t == nullptr || (layer.name.find("1x1") == std::string::npos && layer.name.find("conv_3x3") == std::string::npos))
                                continue;
                            const Impl::CustomLayer::StampedPlansForDiagnostics plans = t->stampedPlansForDiagnostics();
                            row.stages.push_back(layer.name + ": " + stagesOf(plans.forward) + " | " + stagesOf(plans.backward));
                        }
                    }
                }
                if (const std::optional<double> us = placeAndTime(o, spec, /*inference=*/true, /*withNorms=*/true).us; us.has_value())
                    row.infer.push_back(us.value());
            } catch (const std::exception& e) {
                row.failure = e.what();
            }
        }
    }
    const auto timed = [](const std::vector<double>& us, const std::vector<double>& base) -> std::string {
        if (us.empty() || base.empty())
            return "-";
        char text[96];
        std::snprintf(text, sizeof(text), "%8.1f (%.3f; %.1f to %.1f)", median(us), median(us) / median(base), *std::min_element(us.begin(), us.end()),
                      *std::max_element(us.begin(), us.end()));
        return text;
    };
    for (const Row& row : rows) {
        if (!row.failure.empty()) {
            std::printf("  %-16s failed: %s\n", row.name.c_str(), row.failure.c_str());
            continue;
        }
        std::printf("  %-16s train_us %s   infer_us %s\n", row.name.c_str(), timed(row.train, rows.front().train).c_str(),
                    timed(row.infer, rows.front().infer).c_str());
        if (row.engines.has_value())
            for (const std::string& line : row.stages) std::printf("      %s\n", line.c_str());
    }
    std::fflush(stdout);
}

// A block's inference with its batch normalizations folded into its convolutions, as a placement does, and apart; each
// with the network's kernel fusion and without. The rows are placed in turn, --placements times over, and a row's time is
// its placements' median. Then each convolution's inference plan in the first folded and the first apart placement.
void runBlockFold(const Options& o, const std::string& kind) {
    BlockSpec spec{kind, o.batch, o.size, o.channels.at(kind), false, false, o.groupWidth};
    spec.fp8 = o.fp8;
    std::printf("\nblock %s, the batch-norm fold%s: batch %lu, %lux%lu, C %lu; inference, us a batch (gated GPU time, %u batches), the median of "
                "%d placements\n",
                kind.c_str(), o.fp8 ? " (FP8 on its convolutions of one group, the faster engine a pass)" : "", spec.batch, spec.size, spec.size,
                spec.channels, o.batches, o.placements);
    struct Row {
        std::string name;
        bool fold;
        bool fusion;
        std::vector<double> infer;
        std::vector<std::string> layers;  // each convolution's inference plan: its stages and its time
        size_t folded = 0;                // how many normalizations the placement folded
        std::string failure;
    };
    std::vector<Row> rows;
    rows.push_back({"apart", false, true, {}, {}, 0, {}});
    rows.push_back({"folded", true, true, {}, {}, 0, {}});
    rows.push_back({"apart, unfused", false, false, {}, {}, 0, {}});
    rows.push_back({"folded, unfused", true, false, {}, {}, 0, {}});
    std::optional<Impl::ScopedFp8ConvolutionEnginesForTests> engines;
    if (o.fp8)
        engines.emplace(Impl::Fp8ConvolutionEngines::TIMED);
    for (int placement = 0; placement < o.placements; ++placement) {
        for (size_t turn = 0; turn < rows.size(); ++turn) {
            Row& row = rows[(turn + static_cast<size_t>(placement)) % rows.size()];
            if (!row.failure.empty())
                continue;
            // Both settings are read while the network is placed.
            if (!row.fold)
                setenv("THOR_BATCHNORM_FOLD", "0", 1);
            if (!row.fusion)
                setenv("THOR_KERNEL_FUSION", "0", 1);
            try {
                const PlacedBlock infer = placeAndTime(o, spec, /*inference=*/true, /*withNorms=*/true);
                if (infer.us.has_value())
                    row.infer.push_back(infer.us.value());
                if (row.layers.empty()) {
                    for (const BlockLayer& layer : infer.built.layers) {
                        const std::shared_ptr<Impl::Layer> physical = physicalOf(infer.placed, layer.id);
                        if (const auto normalization = std::dynamic_pointer_cast<Impl::BatchNormalization>(physical))
                            row.folded += normalization->isFolded() ? 1 : 0;
                        const std::shared_ptr<Impl::CustomLayer> convolution = std::dynamic_pointer_cast<Impl::CustomLayer>(physical);
                        if (convolution == nullptr || (layer.name.find("1x1") == std::string::npos && layer.name.find("3x3") == std::string::npos))
                            continue;
                        const std::shared_ptr<Impl::StampedExecutionPlan> plan = convolution->stampedPlansForDiagnostics(/*evaluation=*/true).forward;
                        row.layers.push_back(layer.name + ": " + stagesOf(plan) + ", " + fmt(timePlan(plan, {}, o.runs, o.samples)) + " us");
                    }
                }
            } catch (const std::exception& e) {
                row.failure = e.what();
            }
            unsetenv("THOR_BATCHNORM_FOLD");
            unsetenv("THOR_KERNEL_FUSION");
        }
    }
    const std::vector<double>& base = rows.front().infer;
    for (const Row& row : rows) {
        if (!row.failure.empty()) {
            std::printf("  %-16s failed: %s\n", row.name.c_str(), row.failure.c_str());
            continue;
        }
        if (row.infer.empty()) {
            std::printf("  %-16s - (the gate opened early)\n", row.name.c_str());
            continue;
        }
        std::printf("  %-16s infer_us %8.1f (%.3f of apart; %.1f to %.1f), %zu normalizations folded\n", row.name.c_str(), median(row.infer),
                    base.empty() ? std::nan("") : median(row.infer) / median(base), *std::min_element(row.infer.begin(), row.infer.end()),
                    *std::max_element(row.infer.begin(), row.infer.end()), row.folded);
    }
    for (const Row& row : rows) {
        if (!row.fusion || !row.failure.empty())
            continue;
        std::printf("  %s, each convolution's inference plan by itself:\n", row.name.c_str());
        for (const std::string& line : row.layers) std::printf("      %s\n", line.c_str());
    }
    std::fflush(stdout);
}

// ---------------------------------------------------------------------------------------------------------------------
// Engines

struct EngineShape {
    std::string block;
    std::string name;
    uint64_t cIn;
    uint64_t cOut;
    uint64_t width = 1;  // the filter's height and width; as a GEMM its width * width taps lie side by side in a row
    uint64_t stride = 1;  // above 1: half the filter's side of zeros all around
    uint64_t groups = 1;

    // A group's, where there are groups.
    uint64_t gemmIn() const { return width * width * cIn / groups; }
    // The output's side for an input's, and the output's positions over the batch: the GEMM's rows.
    uint64_t outSize(uint64_t size) const { return stride == 1 ? size : stridedSize(size, width, stride); }
    uint64_t rows(const Options& o) const { return o.batch * outSize(o.size) * outSize(o.size); }
};

// The time of an engine's work, by stage (the loss's gradient, every backward's first FusedKernel, left out): the
// convolutions or GEMMs, the FP8 stores, and any other stage.
struct EngineWork {
    double compute = 0.0;
    double stores = 0.0;
    double other = 0.0;
};
struct EngineResult {
    EngineWork forward;
    EngineWork backward;
};

std::vector<EngineShape> engineShapes(const Options& o) {
    std::vector<EngineShape> shapes;
    for (const std::string& kind : o.blocks) {
        const uint64_t c = o.channels.at(kind);
        if (kind == "mobilenetv2") {
            shapes.push_back({kind, "expand_1x1", c, 6 * c});
            shapes.push_back({kind, "project_1x1", 6 * c, c});
        } else if (kind == "convnext") {
            shapes.push_back({kind, "pw1_1x1", c, 4 * c});
            shapes.push_back({kind, "pw2_1x1", 4 * c, c});
        } else if (kind == "resnet50") {
            shapes.push_back({kind, "reduce_1x1", 4 * c, c});
            shapes.push_back({kind, "conv_3x3", c, c, 3});
            shapes.push_back({kind, "expand_1x1", c, 4 * c});
        } else if (kind == "resnet50down") {
            shapes.push_back({kind, "conv_3x3", c, c, 3, 2});
            shapes.push_back({kind, "shortcut_1x1", 2 * c, 4 * c, 1, 2});
        }
    }
    return shapes;
}

// nullopt where the engine refused the shape or failed (it has printed why).
// kernels: the layers' kernels while a convolution is placed (cuDNN, Thor's direct ones, or the rule), with its row's label.
std::optional<EngineResult> runEngine(const Options& o,
                                      const EngineShape& shape,
                                      const std::string& engine,
                                      std::optional<Impl::ConvNdLayerKernels> kernels = std::nullopt,
                                      const std::string& label = "") {
    const Impl::DataType bf16 = Impl::DataType::BF16;
    const uint64_t rows = shape.rows(o), outSize = shape.outSize(o.size);
    const bool conv = engine == "conv2d" || engine == "conv2d_fp8";
    const std::vector<uint64_t> inDims = conv ? std::vector<uint64_t>{o.size, o.size, shape.cIn} : std::vector<uint64_t>{shape.gemmIn()};
    const std::vector<uint64_t> outDims = conv ? std::vector<uint64_t>{outSize, outSize, shape.cOut} : std::vector<uint64_t>{shape.cOut};
    const uint64_t batch = conv ? o.batch : rows;
    EngineResult result;

    std::printf("  %-11s %-12s %-10s ", shape.block.c_str(), shape.name.c_str(), (label.empty() ? engine : label).c_str());
    std::fflush(stdout);
    try {
        Thor::Network network("conv_engine_" + shape.block + "_" + shape.name + "_" + engine +
                              (kernels.has_value() ? "_kernels" + std::to_string(static_cast<int>(kernels.value())) : std::string()));
        Thor::NetworkInput features = Thor::NetworkInput::Builder().network(network).name("features").dimensions(inDims).dataType(bf16).build();
        Thor::NetworkInput labels = Thor::NetworkInput::Builder().network(network).name("labels").dimensions(outDims).dataType(bf16).build();
        const Thor::Tensor x = Thor::GradientRivet::Builder().network(network).tensor(features.getFeatureOutput().value()).build().getFeatureOutput().value();
        uint64_t id = 0;
        Thor::Tensor y;
        if (conv) {
            Thor::Convolution2d::Builder builder;
            builder.network(network)
                .featureInput(x)
                .numOutputChannels(static_cast<uint32_t>(shape.cOut))
                .filterHeight(static_cast<uint32_t>(shape.width))
                .filterWidth(static_cast<uint32_t>(shape.width))
                .verticalStride(static_cast<uint32_t>(shape.stride))
                .horizontalStride(static_cast<uint32_t>(shape.stride))
                .groups(static_cast<uint32_t>(shape.groups))
                .hasBias(false)
                .noActivation();
            const uint32_t half = static_cast<uint32_t>(shape.width / 2);
            if (shape.stride == 1)
                builder.samePadding();
            else
                builder.padding(half, half, half, half);
            if (engine == "conv2d_fp8")
                builder.fp8BlockScaling(Impl::Expression::Fp8MatmulRecipe{.forward = true, .lhs_gradient = true, .rhs_gradient = true});
            Thor::Convolution2d layer = builder.build();
            id = layer.getId();
            y = layer.getFeatureOutput().value();
        } else {
            Thor::FullyConnected::Builder builder;
            builder.network(network).featureInput(x).numOutputFeatures(static_cast<uint32_t>(shape.cOut)).hasBias(false).noActivation();
            if (engine == "gemm_fp8")
                builder.fp8BlockScaling(Impl::Expression::Fp8MatmulRecipe{.forward = true, .lhs_gradient = true, .rhs_gradient = true});
            Thor::FullyConnected layer = builder.build();
            id = layer.getId();
            y = layer.getFeatureOutput().value();
        }
        Thor::MSE loss = Thor::MSE::Builder()
                             .network(network)
                             .predictions(y)
                             .labels(labels.getFeatureOutput().value())
                             .build();
        Thor::NetworkOutput::Builder().network(network).name("loss").inputTensor(loss.getLoss()).dataType(Impl::DataType::FP32).build();
        (void)Thor::Sgd::Builder().network(network).initialLearningRate(1.0e-20f).decay(0.0f).momentum(0.0f).build();

        Impl::clearFp8ConvolutionContestsForTests();
        if (engine == "gemm_fp8")
            setenv("THOR_FP8_INPUT_COPIES", "0", 1);
        if (kernels.has_value()) {
            Impl::clearConvNdLayerContestsForTests();
            Impl::setConvNdLayerKernelsForTests(kernels);
        }
        std::shared_ptr<Thor::PlacedNetwork> placed;
        try {
            placed = network.place(static_cast<uint32_t>(batch), false, std::vector<int32_t>{0}, 1);
        } catch (...) {
            unsetenv("THOR_FP8_INPUT_COPIES");
            if (kernels.has_value())
                Impl::setConvNdLayerKernelsForTests(std::nullopt);
            throw;
        }
        unsetenv("THOR_FP8_INPUT_COPIES");
        if (kernels.has_value())
            Impl::setConvNdLayerKernelsForTests(std::nullopt);
        {
            Runner runner(placed,
                          {{"features", deviceBf16(withBatch(batch, inDims), 1, 1.0f)}, {"labels", deviceBf16(withBatch(batch, outDims), 2, 0.5f)}},
                          /*inference=*/false);
            runner.warm(3);
        }
        const std::shared_ptr<Impl::CustomLayer> layer = customLayerOf(placed, id);
        if (layer == nullptr)
            throw std::runtime_error("the layer did not stamp as a CustomLayer");
        const Impl::CustomLayer::StampedPlansForDiagnostics plans = layer->stampedPlansForDiagnostics();
        const double fwd = timePlan(plans.forward, {}, o.runs, o.samples);
        const double bwd = timePlan(plans.backward, plans.backward_runtime_scalars, o.runs, o.samples);
        const double gflop = 2.0 * static_cast<double>(rows) * static_cast<double>(shape.gemmIn()) * static_cast<double>(shape.cOut) / 1.0e9;
        std::printf("fwd %8s us %7.1f TFLOP/s   bwd %8s us %7.1f TFLOP/s\n",
                    fmt(fwd).c_str(),
                    1.0e3 * gflop / fwd,
                    fmt(bwd).c_str(),
                    1.0e3 * 2.0 * gflop / bwd);
        for (const auto& [direction, plan, scalars] :
             std::vector<std::tuple<std::string, std::shared_ptr<Impl::StampedExecutionPlan>, std::unordered_map<std::string, float>>>{
                 {"fwd", plans.forward, {}}, {"bwd", plans.backward, plans.backward_runtime_scalars}}) {
            if (plan == nullptr)
                continue;
            const std::vector<std::string> kinds = plan->stageKindNames();
            const std::vector<Impl::StageIoDiagnostic> io = plan->stageIoDiagnostics();
            EngineWork& work = direction == "fwd" ? result.forward : result.backward;
            bool lossGradient = direction == "bwd";  // still to come: the backward's first FusedKernel
            for (size_t s = 0; s < plan->stageCountForDiagnostics(); ++s) {
                const double us = timePlan(plan, scalars, o.runs, o.samples, static_cast<int>(s));
                const std::string kind = s < kinds.size() ? kinds[s] : "";
                if (kind == "FusedKernel" && lossGradient)
                    lossGradient = false;
                else if (kind == "Matmul" || kind == "Fp8Convolution" || kind.rfind("Convolution", 0) == 0 || kind.rfind("DirectConv", 0) == 0)
                    work.compute += us;
                else if (kind == "Fp8BlockStore")
                    work.stores += us;
                else
                    work.other += us;
                std::printf("      %s stage %zu %-14s %9s us  %s\n",
                            direction.c_str(),
                            s,
                            s < kinds.size() ? kinds[s].c_str() : "?",
                            fmt(us).c_str(),
                            s < io.size() ? io[s].detail.c_str() : "");
            }
        }
        for (const Impl::Fp8ConvolutionContestResult& contest : Impl::keptFp8ConvolutionContests()) {
            std::printf("      contest: %-7s FP8 %s us, cuDNN %s us  (%s)%s%s\n",
                        contest.fp8 ? "FP8" : "cuDNN",
                        fmt(contest.fp8_us).c_str(),
                        fmt(contest.cudnn_us).c_str(),
                        contest.key.c_str(),
                        contest.fp8_failure.empty() ? "" : "; FP8 failed: ",
                        contest.fp8_failure.c_str());
        }
        std::fflush(stdout);
        return result;
    } catch (const std::exception& e) {
        std::printf("refused or failed: %s\n", e.what());
    }
    std::fflush(stdout);
    return std::nullopt;
}

// What the GEMMs alone leave of conv2d's time (the file header's "room").
void printRoom(const EngineShape& shape,
               const std::optional<EngineResult>& conv,
               const std::optional<EngineResult>& bf16,
               const std::optional<EngineResult>& fp8) {
    if (!conv.has_value())
        return;
    for (const bool forward : {true, false}) {
        const auto of = [&](const EngineResult& r) { return forward ? r.forward : r.backward; };
        const double convUs = of(conv.value()).compute;
        std::printf("  room  %-12s %s: conv2d %s us", shape.name.c_str(), forward ? "fwd  " : "dX+dW", fmt(convUs).c_str());
        if (bf16.has_value())
            std::printf(" | BF16 GEMM %s", fmt(of(bf16.value()).compute).c_str());
        if (fp8.has_value()) {
            const EngineWork work = of(fp8.value());
            std::printf(" | FP8 GEMM %s, which leaves %s us to quantize in; the layer's own stores took %s",
                        fmt(work.compute).c_str(),
                        fmt(convUs - work.compute).c_str(),
                        fmt(work.stores).c_str());
            if (work.other > 0.0)
                std::printf(" (and other stages %s)", fmt(work.other).c_str());
        }
        std::printf("\n");
    }
}

// An FP8 GEMM under block scales on dense operands (their leading dimensions their columns), D in BF16: selected and
// materialized once, then launched.
class BlockScaledGemm {
   public:
    BlockScaledGemm(uint64_t rowsA, uint64_t colsA, uint64_t rowsB, uint64_t colsB, bool transposeA, bool transposeB)
        : colsA_(static_cast<int>(colsA)), colsB_(static_cast<int>(colsB)), colsD_(static_cast<int>(transposeB ? rowsB : colsB)) {
        const auto types = Impl::CublasMatrixMultiply::MatmulDataTypes::fp8BlockScaled(
            Impl::DataType::FP8_E4M3, Impl::DataType::FP8_E4M3, Impl::DataType::BF16);
        Impl::CublasMatrixMultiply& gemms = Impl::CublasMatrixMultiply::instance();
        const int a = static_cast<int>(rowsA), b = static_cast<int>(rowsB);
        // Chosen as Fp8Convolution chooses its GEMMs: for operands written just before, the same memory every time. (Through
        // patch 2442 these were chosen on cold operands, and a forward's GEMM at 28x28x128 took 34.6 us here where the layer's
        // took 28.3: Log 223.)
        const CublasOperandReuse reuse{.a = true, .b = true};
        gemms.chooseOptimalGemmKernel(0, a, colsA_, b, colsB_, colsA_, colsB_, colsD_, colsD_, transposeA, transposeB, false, types, false,
                                      CublasOperandAlignment{}, reuse);
        kernel_.emplace(gemms.materializeSelectedGemmKernel(0, a, colsA_, b, colsB_, colsA_, colsB_, colsD_, colsD_, transposeA, transposeB, false, types,
                                                            true, CublasStridedBatchConfig::single(), CublasOperandAlignment{}, reuse));
        if (const uint64_t bytes = kernel_->getWorkspaceSizeInBytes(0); bytes > 0)
            workspace_ = gpuTensor(Impl::DataType::UINT8, {bytes});
        d_ = gpuTensor(Impl::DataType::BF16, {transposeA ? colsA : rowsA, static_cast<uint64_t>(colsD_)});
    }
    void run(const Impl::Tensor& a, const Impl::Tensor& scalesA, const Impl::Tensor& b, const Impl::Tensor& scalesB, Stream& stream) {
        const float alpha = 1.0f, beta = 0.0f;
        kernel_->executeKernel(a, b, d_, d_, colsA_, colsB_, colsD_, colsD_, workspace_, &alpha, &beta, stream, Impl::CublasScalarPointerMode::Host,
                               Impl::CublasMatrixMultiply::Fp8MatmulScales::blocks(scalesA.getMemPtr<uint8_t>(), scalesB.getMemPtr<uint8_t>()));
    }

    static Impl::Tensor gpuTensor(Impl::DataType dtype, const std::vector<uint64_t>& dims) {
        return Impl::Tensor(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::GPU, 0), Impl::TensorDescriptor(dtype, dims));
    }

   private:
    int colsA_, colsB_, colsD_;
    std::optional<Impl::Tensor> workspace_;
    std::optional<Impl::CublasKernel> kernel_;
    Impl::Tensor d_;
};

// The median over samples of a pass of `runs` runs, a run's share (timePlan's measure).
double timeRuns(const std::function<void()>& run, Stream& stream, int runs, int samples) {
    run();
    stream.synchronize();
    std::vector<double> perRun;
    for (int s = 0; s < samples; ++s) {
        Event start = stream.putEvent(true);
        for (int r = 0; r < runs; ++r) run();
        Event stop = stream.putEvent(true, true);
        perRun.push_back(1000.0 * stop.synchronizeAndReportElapsedTimeInMilliseconds(start) / runs);
    }
    return median(perRun);
}

// The 3x3 as FP8 GEMMs on planes that the unfold writes as FP8 blocks (the file header's unfold_fp8).
void runUnfoldEngine(const Options& o, const EngineShape& shape, const std::optional<EngineResult>& conv) {
    std::printf("  %-11s %-12s %-10s ", shape.block.c_str(), shape.name.c_str(), "unfold_fp8");
    std::fflush(stdout);
    // Its own stores lay the operands out for channels in 32s only: a layer's FP8 stage has the launches for other counts.
    if (shape.cIn % 32 != 0 || shape.cOut % 32 != 0) {
        std::printf("- (channels that are no multiples of 32: see conv2d_fp8's stages)\n");
        std::fflush(stdout);
        return;
    }
    try {
        const Impl::DataType bf16 = Impl::DataType::BF16, e4m3 = Impl::DataType::FP8_E4M3, u8 = Impl::DataType::UINT8;
        const auto gpuTensor = &BlockScaledGemm::gpuTensor;
        Stream stream(0);
        const uint64_t rows = o.batch * o.size * o.size, taps = shape.width * shape.width;
        const uint64_t in = shape.cIn, out = shape.cOut;
        const auto random = [&](const std::vector<uint64_t>& dims) {
            Impl::Tensor t = gpuTensor(bf16, dims);
            t.fillRandom(-1.0, 1.0, stream);
            return t;
        };
        const Impl::Tensor x = random({o.batch, o.size, o.size, in}), dy = random({o.batch, o.size, o.size, out});
        const Impl::Tensor filter = random({out, taps * in}), mirrored = random({taps * out, in});

        struct Fp8 {
            Impl::Tensor values, scales;
        };
        // The filter's stores: [out, taps * in] along rows for the forward, the mirrored [taps * out, in] along columns.
        const auto filterSpec = [&](uint64_t columns, bool alongRows) {
            Impl::Fp8BlockStore::Spec spec;
            spec.columns = columns;
            (alongRows ? spec.along_rows : spec.along_columns) = e4m3;
            return spec;
        };
        const Impl::Fp8BlockStoreKernel filterStore(filterSpec(taps * in, true), 0), mirroredStore(filterSpec(in, false), 0);
        Fp8 filterRows{gpuTensor(e4m3, {out, taps * in}), gpuTensor(u8, {Impl::Fp8BlockStore::alongRowsScaleBytes(filterStore.spec(), out)})};
        Fp8 mirroredColumns{gpuTensor(e4m3, {taps * out, in}),
                            gpuTensor(u8, {Impl::Fp8BlockStore::alongColumnsScaleBytes(mirroredStore.spec(), taps * out)})};

        const auto unfoldSpec = [&](uint64_t channels, bool alongRows, bool alongColumns, bool columnsUnfolded) {
            Impl::Fp8UnfoldStore::Spec spec;
            spec.height = spec.width = static_cast<uint32_t>(o.size);
            spec.channels = static_cast<uint32_t>(channels);
            spec.kernel_height = spec.kernel_width = static_cast<uint32_t>(shape.width);
            if (alongRows)
                spec.along_rows = e4m3;
            if (alongColumns)
                spec.along_columns = e4m3;
            spec.columns_unfolded = columnsUnfolded;
            return spec;
        };
        const Impl::Fp8UnfoldStoreKernel xRowsStore(unfoldSpec(in, true, false, true), 0), xColumnsStore(unfoldSpec(in, false, true, true), 0),
            dyStore(unfoldSpec(out, true, true, false), 0);
        // Every set of planes is read by the GEMM after it and by nothing else, so one tensor holds them all in turn, as the
        // network's scratch would: the L2 keeps one set, not three. (A set of another shape, where C_in is not C_out or the
        // batch no multiple of 32, takes a tensor of its own.)
        const Impl::Tensor sharedPlanes = gpuTensor(e4m3, {rows, taps * in});
        const auto planesTensor = [&](uint64_t planeRows, uint64_t planeColumns) {
            return planeRows == rows && planeColumns == taps * in ? sharedPlanes : gpuTensor(e4m3, {planeRows, planeColumns});
        };
        Impl::Tensor planeScales = gpuTensor(u8, {std::max({Impl::Fp8UnfoldStore::alongRowsScaleBytes(xRowsStore.spec(), o.batch),
                                                            Impl::Fp8UnfoldStore::alongColumnsScaleBytes(xColumnsStore.spec(), o.batch),
                                                            Impl::Fp8UnfoldStore::alongRowsScaleBytes(dyStore.spec(), o.batch)})});
        const uint64_t k = Impl::Fp8UnfoldStore::alongColumnsRows(xColumnsStore.spec(), o.batch);
        Fp8 xRows{sharedPlanes, planeScales}, xColumns{planesTensor(k, taps * in), planeScales}, dyRows{planesTensor(rows, taps * out), planeScales};
        Fp8 dyColumns{gpuTensor(e4m3, {Impl::Fp8UnfoldStore::alongColumnsRows(dyStore.spec(), o.batch), dyStore.spec().columnsColumns()}),
                      gpuTensor(u8, {Impl::Fp8UnfoldStore::alongColumnsScaleBytes(dyStore.spec(), o.batch)})};
        Impl::Tensor scratch = gpuTensor(u8, {std::max(Impl::Fp8UnfoldStore::scratchBytes(xRowsStore.spec(), o.batch),
                                                       Impl::Fp8UnfoldStore::scratchBytes(dyStore.spec(), o.batch))});

        BlockScaledGemm forwardGemm(rows, taps * in, out, taps * in, false, true);
        BlockScaledGemm dxGemm(rows, taps * out, taps * out, in, false, false);
        BlockScaledGemm dwGemm(k, out, k, taps * in, true, false);

        struct Launch {
            std::string name;
            std::function<void()> run;
            uint64_t bytes;  // read and written by a store
        };
        const uint64_t xBytes = rows * in * 2, dyBytes = rows * out * 2, planes = rows * taps * in, filterBytes = taps * in * out;
        const std::vector<Launch> forward = {
            {"filter", [&]() { filterStore.run(filter, {}, {}, {.along_rows = &filterRows.values, .along_rows_scales = &filterRows.scales}, out, stream); },
             3 * filterBytes},
            {"x planes, rows", [&]() { xRowsStore.run(x, {.along_rows = &xRows.values, .along_rows_scales = &xRows.scales}, scratch, o.batch, stream); },
             xBytes + planes},
            {"GEMM", [&]() { forwardGemm.run(xRows.values, xRows.scales, filterRows.values, filterRows.scales, stream); }, 0}};
        const std::vector<Launch> backward = {
            {"mirrored filter",
             [&]() {
                 mirroredStore.run(mirrored, {}, {}, {.along_columns = &mirroredColumns.values, .along_columns_scales = &mirroredColumns.scales},
                                   taps * out, stream);
             },
             3 * filterBytes},
            {"dY planes, rows + dY, columns",
             [&]() {
                 dyStore.run(dy,
                             {.along_rows = &dyRows.values,
                              .along_rows_scales = &dyRows.scales,
                              .along_columns = &dyColumns.values,
                              .along_columns_scales = &dyColumns.scales},
                             scratch,
                             o.batch,
                             stream);
             },
             dyBytes + rows * (taps + 1) * out},
            {"dX GEMM", [&]() { dxGemm.run(dyRows.values, dyRows.scales, mirroredColumns.values, mirroredColumns.scales, stream); }, 0},
            {"x planes, columns",
             [&]() { xColumnsStore.run(x, {.along_columns = &xColumns.values, .along_columns_scales = &xColumns.scales}, scratch, o.batch, stream); },
             xBytes + planes},
            {"dW GEMM", [&]() { dwGemm.run(dyColumns.values, dyColumns.scales, xColumns.values, xColumns.scales, stream); }, 0}};
        const auto whole = [&](const std::vector<Launch>& launches) {
            for (const Launch& launch : launches) launch.run();
        };
        const double forwardUs = timeRuns([&]() { whole(forward); }, stream, o.runs, o.samples);
        const double backwardUs = timeRuns([&]() { whole(backward); }, stream, o.runs, o.samples);
        const double stepUs = timeRuns([&]() { whole(forward); whole(backward); }, stream, o.runs, o.samples);
        std::printf("fwd %8s us   bwd %8s us   step %8s us\n", fmt(forwardUs).c_str(), fmt(backwardUs).c_str(), fmt(stepUs).c_str());
        for (const bool isForward : {true, false}) {
            for (const Launch& launch : isForward ? forward : backward) {
                const double us = timeRuns(launch.run, stream, o.runs, o.samples);
                std::printf("      %s %-30s %9s us", isForward ? "fwd" : "bwd", launch.name.c_str(), fmt(us).c_str());
                if (launch.bytes > 0)
                    std::printf("  %7.1f MB, %5.2f TB/s", static_cast<double>(launch.bytes) / 1.0e6, static_cast<double>(launch.bytes) / us / 1.0e6);
                std::printf("\n");
            }
        }
        // The forward's unfold, each of its two launches by itself.
        const auto xRowsLaunch = [&](Impl::Fp8UnfoldStoreKernel::Launches launches) {
            return timeRuns(
                [&]() { xRowsStore.run(x, {.along_rows = &xRows.values, .along_rows_scales = &xRows.scales}, scratch, o.batch, stream, launches); },
                stream, o.runs, o.samples);
        };
        const double valuesUs = xRowsLaunch(Impl::Fp8UnfoldStoreKernel::Launches::VALUES);
        const double scalesUs = xRowsLaunch(Impl::Fp8UnfoldStoreKernel::Launches::SCALES);
        std::printf("      x planes, rows: the values' launch %s us, the scales' %s us; registers %u, blocks an SM %u\n",
                    fmt(valuesUs).c_str(),
                    fmt(scalesUs).c_str(),
                    xRowsStore.registersPerThread(),
                    xRowsStore.blocksPerSm());
        if (conv.has_value()) {
            const double f = conv.value().forward.compute, b = conv.value().backward.compute;
            std::printf("  against conv2d: fwd %s of %s us (%.2f), dX+dW %s of %s us (%.2f), the step %s of %s us (%.2f)\n",
                        fmt(forwardUs).c_str(), fmt(f).c_str(), forwardUs / f,
                        fmt(backwardUs).c_str(), fmt(b).c_str(), backwardUs / b,
                        fmt(stepUs).c_str(), fmt(f + b).c_str(), stepUs / (f + b));
        }
    } catch (const std::exception& e) {
        std::printf("refused or failed: %s\n", e.what());
    }
    std::fflush(stdout);
}

// A strided convolution's forward and filter gradient as FP8 GEMMs, launch by launch (the file header's unfold_fp8 for
// resnet50down): what Fp8Convolution runs there, each launch timed by itself and each pass as a whole.
void runStridedUnfoldEngine(const Options& o, const EngineShape& shape, const std::optional<EngineResult>& conv) {
    std::printf("  %-11s %-12s %-10s ", shape.block.c_str(), shape.name.c_str(), "unfold_fp8");
    std::fflush(stdout);
    // Its own stores lay the operands out for channels in 32s only: a layer's FP8 stage has the launches for other counts.
    if (shape.cIn % 32 != 0 || shape.cOut % 32 != 0) {
        std::printf("- (channels that are no multiples of 32: see conv2d_fp8's stages)\n");
        std::fflush(stdout);
        return;
    }
    try {
        const Impl::DataType bf16 = Impl::DataType::BF16, e4m3 = Impl::DataType::FP8_E4M3, u8 = Impl::DataType::UINT8;
        const auto gpuTensor = &BlockScaledGemm::gpuTensor;
        Stream stream(0);
        const uint64_t outSize = shape.outSize(o.size), rows = shape.rows(o), taps = shape.width * shape.width;
        const uint64_t in = shape.cIn, out = shape.cOut;
        const auto random = [&](const std::vector<uint64_t>& dims) {
            Impl::Tensor t = gpuTensor(bf16, dims);
            t.fillRandom(-1.0, 1.0, stream);
            return t;
        };
        const Impl::Tensor x = random({o.batch, o.size, o.size, in}), dy = random({o.batch, outSize, outSize, out});
        const Impl::Tensor filter = random({out, taps * in});

        struct Fp8 {
            Impl::Tensor values, scales;
        };
        Impl::Fp8BlockStore::Spec filterSpec;
        filterSpec.columns = taps * in;
        filterSpec.along_rows = e4m3;
        const Impl::Fp8BlockStoreKernel filterStore(filterSpec, 0);
        Fp8 filterRows{gpuTensor(e4m3, {out, taps * in}), gpuTensor(u8, {Impl::Fp8BlockStore::alongRowsScaleBytes(filterStore.spec(), out)})};

        // x's planes at the stride, along rows or along columns; and dY as it lies, along columns, its rows in their order.
        const auto planesSpec = [&](bool alongRows) {
            Impl::Fp8UnfoldStore::Spec spec;
            spec.height = spec.width = static_cast<uint32_t>(o.size);
            spec.channels = static_cast<uint32_t>(in);
            spec.kernel_height = spec.kernel_width = static_cast<uint32_t>(shape.width);
            spec.stride_height = spec.stride_width = static_cast<uint32_t>(shape.stride);
            spec.out_height = spec.out_width = static_cast<uint32_t>(outSize);
            (alongRows ? spec.along_rows : spec.along_columns) = e4m3;
            return spec;
        };
        Impl::Fp8UnfoldStore::Spec dySpec;
        dySpec.height = dySpec.width = static_cast<uint32_t>(outSize);
        dySpec.channels = static_cast<uint32_t>(out);
        dySpec.kernel_height = dySpec.kernel_width = 1;
        dySpec.along_columns = e4m3;
        dySpec.columns_unfolded = false;
        const Impl::Fp8UnfoldStoreKernel xRowsStore(planesSpec(true), 0), xColumnsStore(planesSpec(false), 0), dyStore(dySpec, 0);
        const uint64_t k = Impl::Fp8UnfoldStore::alongColumnsRows(xColumnsStore.spec(), o.batch);
        // One tensor holds the planes of both passes in turn, as the layer's scratch does (two where the batch is no
        // multiple of 32, and the tensor along columns has more rows).
        const Impl::Tensor rowPlanes = gpuTensor(e4m3, {rows, taps * in});
        const Impl::Tensor columnPlanes = k == rows ? rowPlanes : gpuTensor(e4m3, {k, taps * in});
        Impl::Tensor planeScales = gpuTensor(u8, {std::max(Impl::Fp8UnfoldStore::alongRowsScaleBytes(xRowsStore.spec(), o.batch),
                                                           Impl::Fp8UnfoldStore::alongColumnsScaleBytes(xColumnsStore.spec(), o.batch))});
        Fp8 xRows{rowPlanes, planeScales}, xColumns{columnPlanes, planeScales};
        Fp8 dyColumns{gpuTensor(e4m3, {k, out}), gpuTensor(u8, {Impl::Fp8UnfoldStore::alongColumnsScaleBytes(dyStore.spec(), o.batch)})};
        Impl::Tensor scratch = gpuTensor(u8, {std::max({Impl::Fp8UnfoldStore::scratchBytes(xRowsStore.spec(), o.batch),
                                                        Impl::Fp8UnfoldStore::scratchBytes(xColumnsStore.spec(), o.batch),
                                                        Impl::Fp8UnfoldStore::scratchBytes(dyStore.spec(), o.batch)})});

        BlockScaledGemm forwardGemm(rows, taps * in, out, taps * in, false, true);
        BlockScaledGemm dwGemm(k, out, k, taps * in, true, false);

        struct Launch {
            std::string name;
            std::function<void()> run;
            uint64_t bytes;  // read and written by a store
        };
        // x's bytes that the unfold reads: the positions that some plane holds (every other one along each axis of a 1x1).
        const uint64_t readSide = shape.width >= shape.stride ? o.size : outSize;
        const uint64_t xBytes = o.batch * readSide * readSide * in * 2, planeBytes = rows * taps * in, filterBytes = taps * in * out;
        const std::vector<Launch> forward = {
            {"filter", [&]() { filterStore.run(filter, {}, {}, {.along_rows = &filterRows.values, .along_rows_scales = &filterRows.scales}, out, stream); },
             3 * filterBytes},
            {"x planes, rows", [&]() { xRowsStore.run(x, {.along_rows = &xRows.values, .along_rows_scales = &xRows.scales}, scratch, o.batch, stream); },
             xBytes + planeBytes},
            {"GEMM", [&]() { forwardGemm.run(xRows.values, xRows.scales, filterRows.values, filterRows.scales, stream); }, 0}};
        const std::vector<Launch> filterGradient = {
            {"dY, columns",
             [&]() { dyStore.run(dy, {.along_columns = &dyColumns.values, .along_columns_scales = &dyColumns.scales}, scratch, o.batch, stream); },
             rows * out * 3},
            {"x planes, columns",
             [&]() { xColumnsStore.run(x, {.along_columns = &xColumns.values, .along_columns_scales = &xColumns.scales}, scratch, o.batch, stream); },
             xBytes + planeBytes},
            {"dW GEMM", [&]() { dwGemm.run(dyColumns.values, dyColumns.scales, xColumns.values, xColumns.scales, stream); }, 0}};
        const auto whole = [&](const std::vector<Launch>& launches) {
            for (const Launch& launch : launches) launch.run();
        };
        const double forwardUs = timeRuns([&]() { whole(forward); }, stream, o.runs, o.samples);
        const double dwUs = timeRuns([&]() { whole(filterGradient); }, stream, o.runs, o.samples);
        std::printf("fwd %8s us   dW %8s us\n", fmt(forwardUs).c_str(), fmt(dwUs).c_str());
        for (const bool isForward : {true, false}) {
            for (const Launch& launch : isForward ? forward : filterGradient) {
                const double us = timeRuns(launch.run, stream, o.runs, o.samples);
                std::printf("      %s %-30s %9s us", isForward ? "fwd" : "dW ", launch.name.c_str(), fmt(us).c_str());
                if (launch.bytes > 0)
                    std::printf("  %7.1f MB, %5.2f TB/s", static_cast<double>(launch.bytes) / 1.0e6, static_cast<double>(launch.bytes) / us / 1.0e6);
                std::printf("\n");
            }
        }
        const auto xRowsLaunch = [&](Impl::Fp8UnfoldStoreKernel::Launches launches) {
            return timeRuns(
                [&]() { xRowsStore.run(x, {.along_rows = &xRows.values, .along_rows_scales = &xRows.scales}, scratch, o.batch, stream, launches); },
                stream, o.runs, o.samples);
        };
        const double valuesUs = xRowsLaunch(Impl::Fp8UnfoldStoreKernel::Launches::VALUES);
        const double scalesUs = xRowsLaunch(Impl::Fp8UnfoldStoreKernel::Launches::SCALES);
        std::printf("      x planes, rows: the values' launch %s us, the scales' %s us; registers %u, blocks an SM %u\n",
                    fmt(valuesUs).c_str(), fmt(scalesUs).c_str(), xRowsStore.registersPerThread(), xRowsStore.blocksPerSm());
        if (conv.has_value())
            std::printf("  against conv2d: fwd %s of %s us (%.2f); dW %s us, against conv2d's CONV2D_BWD_FILTER stage above\n",
                        fmt(forwardUs).c_str(), fmt(conv.value().forward.compute).c_str(), forwardUs / conv.value().forward.compute, fmt(dwUs).c_str());
    } catch (const std::exception& e) {
        std::printf("refused or failed: %s\n", e.what());
    }
    std::fflush(stdout);
}

void runEngines(const Options& o) {
    std::printf("\nEngines: rows %lu (batch %lu x %lux%lu; a strided shape's rows are its output's), BF16 in and out, no bias, no activation; us a "
                "plan (warm)\n",
                o.batch * o.size * o.size,
                o.batch,
                o.size,
                o.size);
    for (const EngineShape& shape : engineShapes(o)) {
        const uint64_t rows = shape.rows(o);
        std::printf("  %s %s: C_in %lu -> C_out %lu, %lux%lu%s, %.1f GFLOP forward; as a GEMM [%lu, %lu] x [%lu, %lu]\n",
                    shape.block.c_str(),
                    shape.name.c_str(),
                    shape.cIn,
                    shape.cOut,
                    shape.width,
                    shape.width,
                    shape.stride == 1 ? "" : (" at stride " + std::to_string(shape.stride)).c_str(),
                    2.0 * static_cast<double>(rows) * static_cast<double>(shape.gemmIn()) * static_cast<double>(shape.cOut) / 1.0e9,
                    rows,
                    shape.gemmIn(),
                    shape.gemmIn(),
                    shape.cOut);
        const std::optional<EngineResult> conv = runEngine(o, shape, "conv2d");
        const std::optional<EngineResult> convFp8 = runEngine(o, shape, "conv2d_fp8");
        if (conv.has_value() && convFp8.has_value()) {
            const double f = conv->forward.compute, b = conv->backward.compute, f8 = convFp8->forward.compute, b8 = convFp8->backward.compute;
            std::printf("  conv2d_fp8 against conv2d: fwd %s of %s us (%.2f), dX+dW %s of %s us (%.2f), both %s of %s us (%.2f)\n",
                        fmt(f8).c_str(), fmt(f).c_str(), f8 / f, fmt(b8).c_str(), fmt(b).c_str(), b8 / b, fmt(f8 + b8).c_str(), fmt(f + b).c_str(),
                        (f8 + b8) / (f + b));
        }
        const std::optional<EngineResult> bf16 = runEngine(o, shape, "gemm_bf16");
        const std::optional<EngineResult> fp8 = runEngine(o, shape, "gemm_fp8");
        printRoom(shape, conv, bf16, fp8);
        if (shape.stride > 1)
            runStridedUnfoldEngine(o, shape, conv);
        else if (shape.width > 1)
            runUnfoldEngine(o, shape, conv);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The engines at a grouped 3x3 (--grouped)

// The grouped convolution as one batched GEMM over its groups, on planes given (the file header's gemms_bf16): the
// forward, dW and dX's planes, each a plan of its own. The three times, us; nullopt where one did not stamp or run.
struct GroupedGemms {
    double forward = 0.0, dw = 0.0, dx = 0.0;
};
std::optional<GroupedGemms> runGroupedGemms(const Options& o, const EngineShape& shape) {
    using Impl::Expression;
    const Impl::DataType bf16 = Impl::DataType::BF16;
    std::printf("  %-11s %-12s %-10s ", shape.block.c_str(), shape.name.c_str(), "gemms_bf16");
    std::fflush(stdout);
    try {
        Stream stream(0);
        const uint64_t rows = shape.rows(o), groups = shape.groups, k = shape.gemmIn(), n = shape.cOut / groups;
        const auto random = [&](const std::vector<uint64_t>& dims) {
            Impl::Tensor t = BlockScaledGemm::gpuTensor(bf16, dims);
            t.fillRandom(-1.0, 1.0, stream);
            return t;
        };
        const Impl::Tensor planes = random({groups, rows, k}), filter = random({groups, k, n}), dy = random({groups, rows, n});
        stream.synchronize();
        const Expression p = Expression::input("planes", bf16, bf16), w = Expression::input("filter", bf16, bf16),
                         d = Expression::input("dy", bf16, bf16);
        const auto timed = [&](const char* name, const Expression& product, const std::unordered_map<std::string, Impl::Tensor>& inputs) {
            const Impl::FusedEquation equation = Impl::FusedEquation::compile(Expression::outputs({{name, product}}).physicalOutputs(), 0);
            const auto plan = std::make_shared<Impl::StampedExecutionPlan>(equation.stamp(inputs, stream));
            return timePlan(plan, {}, o.runs, o.samples);
        };
        GroupedGemms us;
        us.forward = timed("y", Expression::matmul(p, w, false, false, std::nullopt, bf16), {{"planes", planes}, {"filter", filter}});
        us.dw = timed("dw", Expression::matmul(p, d, true, false, std::nullopt, bf16), {{"planes", planes}, {"dy", dy}});
        us.dx = timed("dx_planes", Expression::matmul(d, w, false, true, std::nullopt, bf16), {{"dy", dy}, {"filter", filter}});
        const double gflop = 2.0 * static_cast<double>(rows) * static_cast<double>(k) * static_cast<double>(shape.cOut) / 1.0e9;
        std::printf("fwd %8s us %7.1f TFLOP/s   dW %8s us   dX planes %8s us   (%lu GEMMs of [%lu, %lu] x [%lu, %lu] in a batch)\n",
                    fmt(us.forward).c_str(), 1.0e3 * gflop / us.forward, fmt(us.dw).c_str(), fmt(us.dx).c_str(), groups, rows, k, k, n);
        std::fflush(stdout);
        return us;
    } catch (const std::exception& e) {
        std::printf("refused or failed: %s\n", e.what());
    }
    std::fflush(stdout);
    return std::nullopt;
}

std::vector<float> hostFloats(const void* device, size_t count, int kind);

// The first `channels` channels of a channels-last device BF16 tensor, as a tensor of their own.
Impl::Tensor firstChannelsOf(const Impl::Tensor& wide, uint64_t channels) {
    const std::vector<uint64_t> dims = wide.getDimensions();
    const uint64_t c = dims.back(), positions = wide.getTotalNumElements() / c;
    const Impl::TensorPlacement cpu(Impl::TensorPlacement::MemDevices::CPU);
    Stream stream(0);
    Impl::Tensor all(cpu, wide.getDescriptor());
    all.copyFromAsync(wide, stream);
    stream.synchronize();
    std::vector<uint64_t> packedDims = dims;
    packedDims.back() = channels;
    Impl::Tensor first(cpu, Impl::TensorDescriptor(Impl::DataType::BF16, packedDims));
    // By bytes: a tensor's typed pointer is its own element type's only (Tensor::getMemPtr).
    const uint8_t* from = static_cast<const uint8_t*>(static_cast<const Impl::Tensor&>(all).getMemPtr<void>());
    uint8_t* to = static_cast<uint8_t*>(first.getMemPtr<void>());
    for (uint64_t position = 0; position < positions; ++position)
        std::memcpy(to + position * channels * 2, from + position * c * 2, channels * 2);
    Impl::Tensor packed(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::GPU, 0), first.getDescriptor());
    packed.copyFromAsync(first, stream);
    stream.synchronize();
    return packed;
}

// cuDNN's grouped convolution, one group's on tensors of its own, and one group's in place in the layer's tensors: each
// pass by the plan contest (CudnnChannelSliceConv2dProbe.h), then the in-place results against the packed ones.
void runGroupedCudnnProbes(const Options& o, uint64_t c, uint64_t groups) {
    const uint64_t group = c / groups, positions = o.batch * o.size * o.size;
    const std::vector<uint64_t> wideDims{o.batch, o.size, o.size, c}, groupDims{o.batch, o.size, o.size, group};
    Stream stream(0);
    Impl::CudnnChannelSliceConv2dProbeSpec spec;
    spec.kernel_height = spec.kernel_width = 3;
    spec.spatial.pre_padding_h = spec.spatial.post_padding_h = spec.spatial.pre_padding_w = spec.spatial.post_padding_w = 1;

    // The pass's operands: x and dY from one pattern each, so that a group's packed tensors hold the wide ones' first
    // channels; the tensor a pass writes starts as a third pattern, which a wide tensor's other channels must keep.
    Impl::Tensor xWide = deviceBf16(wideDims, 1, 1.0f), dyWide = deviceBf16(wideDims, 2, 0.01f);
    Impl::Tensor wGrouped = deviceBf16({c, 3, 3, group}, 3, 0.05f), wOne = deviceBf16({group, 3, 3, group}, 3, 0.05f);
    const Impl::Tensor xOne = firstChannelsOf(xWide, group), dyOne = firstChannelsOf(dyWide, group);

    struct Row {
        const char* name;
        double us[3] = {std::nan(""), std::nan(""), std::nan("")};
    };
    Row rows[3] = {{"grouped"}, {"one group, packed"}, {"one group, in place"}};
    const char* passNames[3] = {"fwd", "dX", "dW"};
    const Impl::CudnnConv2dProbePass passes[3] = {Impl::CudnnConv2dProbePass::FORWARD, Impl::CudnnConv2dProbePass::BACKWARD_DATA,
                                                  Impl::CudnnConv2dProbePass::BACKWARD_FILTER};
    std::printf("  cuDNN by the plan contest (operands cold): GPU us a run, the host's time to queue one, and the winning plan\n");
    for (int pass = 0; pass < 3; ++pass) {
        spec.pass = passes[pass];
        std::vector<float> packedResult, before, after;
        for (int row = 0; row < 3; ++row) {
            const bool grouped = row == 0, inPlace = row == 2;
            spec.channels_in = spec.channels_out = grouped ? c : group;
            spec.filter_channels = group;
            try {
                // The written operand afresh; the read ones as they are.
                Impl::Tensor x = pass == 1 ? deviceBf16(grouped || inPlace ? wideDims : groupDims, 7, 3.0f) : (grouped || inPlace ? xWide : xOne);
                Impl::Tensor y = pass == 0 ? deviceBf16(grouped || inPlace ? wideDims : groupDims, 7, 3.0f) : (grouped || inPlace ? dyWide : dyOne);
                Impl::Tensor w = pass == 2 ? deviceBf16(grouped ? std::vector<uint64_t>{c, 3, 3, group} : std::vector<uint64_t>{group, 3, 3, group}, 7, 3.0f)
                                           : (grouped ? wGrouped : wOne);
                const Impl::Tensor& written = pass == 0 ? y : pass == 1 ? x : w;
                if (inPlace && pass != 2)
                    before = hostFloats(written.getMemPtr<void>(), written.getTotalNumElements(), 1);
                const Impl::CudnnFusedConv1dProbeResult result = Impl::probeCudnnChannelSliceConv2d(spec, x, w, y, stream);
                if (!result.supported) {
                    std::printf("    %-20s %-3s  cuDNN does not run it: %s (%ld plans, %zu built)\n", rows[row].name, passNames[pass],
                                result.message.c_str(), static_cast<long>(result.plans), result.candidates);
                    continue;
                }
                rows[row].us[pass] = result.us;
                std::printf("    %-20s %-3s %9s us, host %s us a run  (%ld plans, %zu built) %s\n", rows[row].name, passNames[pass],
                            fmt(result.us).c_str(), fmt(result.host_us).c_str(), static_cast<long>(result.plans), result.candidates,
                            result.winner.c_str());
                if (row == 1)
                    packedResult = hostFloats(written.getMemPtr<void>(), written.getTotalNumElements(), 1);
                if (!inPlace || packedResult.empty())
                    continue;
                // In place against packed: the group's channels (dW: the whole filter gradient), and the wide tensor's others.
                after = hostFloats(written.getMemPtr<void>(), written.getTotalNumElements(), 1);
                double difference = 0.0, largest = 0.0;
                uint64_t changed = 0;
                if (pass == 2) {
                    for (size_t i = 0; i < after.size(); ++i) {
                        difference = std::max(difference, std::fabs(static_cast<double>(after[i]) - packedResult[i]));
                        largest = std::max(largest, std::fabs(static_cast<double>(packedResult[i])));
                    }
                } else {
                    for (uint64_t position = 0; position < positions; ++position) {
                        for (uint64_t channel = 0; channel < c; ++channel) {
                            const float value = after[position * c + channel];
                            if (channel < group) {
                                const float packed = packedResult[position * group + channel];
                                difference = std::max(difference, std::fabs(static_cast<double>(value) - packed));
                                largest = std::max(largest, std::fabs(static_cast<double>(packed)));
                            } else if (!(value == before[position * c + channel])) {
                                ++changed;
                            }
                        }
                    }
                }
                std::printf("    %-20s %-3s  against packed: largest difference %.3g of values up to %.3g", "", passNames[pass], difference, largest);
                if (pass != 2)
                    std::printf("; of the tensor's other %lu channels, %lu values changed (0 is right)", c - group, changed);
                std::printf("\n");
            } catch (const std::exception& e) {
                std::printf("    %-20s %-3s  failed: %s\n", rows[row].name, passNames[pass], e.what());
            }
            std::fflush(stdout);
        }
    }
    const double g = static_cast<double>(groups);
    for (int row = 1; row < 3; ++row) {
        std::printf("  cuDNN %s, times the %lu groups, against grouped:", rows[row].name, groups);
        for (int pass = 0; pass < 3; ++pass)
            std::printf(" %s %s of %s us (%.2f)%s", passNames[pass], fmt(g * rows[row].us[pass]).c_str(), fmt(rows[0].us[pass]).c_str(),
                        g * rows[row].us[pass] / rows[0].us[pass], pass == 2 ? "\n" : ",");
    }
    std::fflush(stdout);
}

void runGrouped(const Options& o) {
    std::printf("\nGrouped 3x3 engines: batch %lu, %lux%lu, BF16 in and out, no bias, no activation; us a plan (warm)\n", o.batch, o.size, o.size);
    for (const std::string& kind : o.blocks) {
        if (kind != "resnext50" && kind != "regnet") {
            std::printf("  %s has no grouped 3x3 (resnext50, regnet)\n", kind.c_str());
            continue;
        }
        const uint64_t c = o.channels.at(kind), groups = blockGroups(kind, c, o.groupWidth), group = c / groups;
        EngineShape shape{kind, "group_3x3", c, c, 3, 1, groups};
        const uint64_t rows = shape.rows(o);
        const double xMb = 2.0 * static_cast<double>(rows) * static_cast<double>(c) / 1.0e6;
        std::printf("  %s group_3x3: C %lu in %lu groups of %lu, %.1f GFLOP forward; x and y %.1f MB each, the planes %.1f MB (an unfold reads x and "
                    "writes them, a fold reads them and writes dX)\n",
                    kind.c_str(), c, groups, group,
                    2.0 * static_cast<double>(rows) * static_cast<double>(shape.gemmIn()) * static_cast<double>(c) / 1.0e9, xMb, 9.0 * xMb);
        const std::optional<EngineResult> cudnn = runEngine(o, shape, "conv2d", Impl::ConvNdLayerKernels::CUDNN, "conv2d (cudnn)");
        const std::optional<EngineResult> direct = runEngine(o, shape, "conv2d", Impl::ConvNdLayerKernels::DIRECT, "conv2d (direct)");
        const std::optional<EngineResult> placed = runEngine(o, shape, "conv2d", Impl::ConvNdLayerKernels::RULE, "conv2d (placed)");
        const std::optional<GroupedGemms> gemms = runGroupedGemms(o, shape);
        const EngineShape one{kind, "one group", group, group, 3, 1, 1};
        const std::optional<EngineResult> oneBf16 = runEngine(o, one, "gemm_bf16");
        const std::optional<EngineResult> oneFp8 = runEngine(o, one, "gemm_fp8");
        const auto probes = [&]() {
            try {
                runGroupedCudnnProbes(o, c, groups);
            } catch (const std::exception& e) {
                std::printf("  cuDNN by the plan contest: failed: %s\n", e.what());
            }
            std::fflush(stdout);
        };
        if (!cudnn.has_value()) {
            probes();
            continue;
        }
        const double f = cudnn->forward.compute, b = cudnn->backward.compute;
        const auto against = [&](const char* name, double forward, double backward) {
            std::printf("  %s against conv2d (cudnn): fwd %s of %s us (%.2f), dX+dW %s of %s us (%.2f), both %.2f\n", name, fmt(forward).c_str(),
                        fmt(f).c_str(), forward / f, fmt(backward).c_str(), fmt(b).c_str(), backward / b, (forward + backward) / (f + b));
        };
        if (direct.has_value())
            against("conv2d (direct)", direct->forward.compute, direct->backward.compute);
        if (placed.has_value())
            against("conv2d (placed)", placed->forward.compute, placed->backward.compute);
        if (gemms.has_value())
            against("gemms_bf16, the GEMMs alone,", gemms->forward, gemms->dw + gemms->dx);
        const double g = static_cast<double>(groups);
        if (oneBf16.has_value())
            against("gemm_bf16, one group's GEMMs times the groups,", g * oneBf16->forward.compute, g * oneBf16->backward.compute);
        if (oneFp8.has_value()) {
            against("gemm_fp8, one group's GEMMs times the groups,", g * oneFp8->forward.compute, g * oneFp8->backward.compute);
            against("gemm_fp8, with its stores, times the groups,", g * (oneFp8->forward.compute + oneFp8->forward.stores),
                    g * (oneFp8->backward.compute + oneFp8->backward.stores));
        }
        probes();
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// A 1x1 with a bias and no activation at inference (--bias-1x1)

void runBias1x1(const Options& o) {
    const Impl::DataType bf16 = Impl::DataType::BF16;
    const uint64_t rows = o.batch * o.size * o.size;
    std::printf("\nA 1x1 with a bias and no activation, inference: batch %lu, %lux%lu, BF16 in and out; us, the median of %d placements (plan: the "
                "layer's plan by itself, warm; network: gated GPU time a batch, %u batches)\n",
                o.batch, o.size, o.size, o.placements, o.batches);
    std::vector<EngineShape> shapes;
    for (const std::string& kind : o.blocks) {
        const uint64_t c = o.channels.at(kind);
        if (kind == "mobilenetv2")
            shapes.push_back({kind, "project_1x1", 6 * c, c});
        else if (kind == "convnext")
            shapes.push_back({kind, "pw2_1x1", 4 * c, c});
        else if (kind == "resnet50")
            shapes.push_back({kind, "expand_1x1", c, 4 * c});
        else
            std::printf("  %s: its 1x1 with no activation at stride 1 is resnet50's expand at half the size\n", kind.c_str());
    }
    struct Engine {
        std::string name;
        std::vector<double> plan, network;
        std::string stages;  // the plan's stages, each with its time by itself
        std::string failure;
    };
    for (const EngineShape& shape : shapes) {
        std::printf("  %s %s: C_in %lu -> C_out %lu, the output %.1f MB\n", shape.block.c_str(), shape.name.c_str(), shape.cIn, shape.cOut,
                    2.0 * static_cast<double>(rows) * static_cast<double>(shape.cOut) / 1.0e6);
        std::vector<Engine> engines{{"conv2d", {}, {}, {}, {}}, {"gemm_bf16", {}, {}, {}, {}}};
        for (int placement = 0; placement < o.placements; ++placement) {
            for (size_t turn = 0; turn < engines.size(); ++turn) {
                Engine& engine = engines[(turn + static_cast<size_t>(placement)) % engines.size()];
                if (!engine.failure.empty())
                    continue;
                try {
                    const bool conv = engine.name == "conv2d";
                    const std::vector<uint64_t> inDims = conv ? std::vector<uint64_t>{o.size, o.size, shape.cIn} : std::vector<uint64_t>{shape.cIn};
                    const uint64_t batch = conv ? o.batch : rows;
                    Thor::Network network("bias_1x1_" + shape.block + "_" + engine.name);
                    Thor::NetworkInput features = Thor::NetworkInput::Builder().network(network).name("features").dimensions(inDims).dataType(bf16).build();
                    const Thor::Tensor x = features.getFeatureOutput().value();
                    uint64_t id = 0;
                    Thor::Tensor y;
                    if (conv) {
                        Thor::Convolution2d layer = Thor::Convolution2d::Builder()
                                                        .network(network)
                                                        .featureInput(x)
                                                        .numOutputChannels(static_cast<uint32_t>(shape.cOut))
                                                        .filterHeight(1)
                                                        .filterWidth(1)
                                                        .samePadding()
                                                        .hasBias(true)
                                                        .noActivation()
                                                        .build();
                        id = layer.getId();
                        y = layer.getFeatureOutput().value();
                    } else {
                        Thor::FullyConnected layer = Thor::FullyConnected::Builder()
                                                         .network(network)
                                                         .featureInput(x)
                                                         .numOutputFeatures(static_cast<uint32_t>(shape.cOut))
                                                         .hasBias(true)
                                                         .noActivation()
                                                         .build();
                        id = layer.getId();
                        y = layer.getFeatureOutput().value();
                    }
                    Thor::NetworkOutput::Builder().network(network).name("output").inputTensor(y).dataType(bf16).build();
                    const std::shared_ptr<Thor::PlacedNetwork> placed =
                        network.place(static_cast<uint32_t>(batch), /*inferenceOnly=*/true, std::vector<int32_t>{0}, 1, /*networkOutputsOnGpu=*/true);
                    {
                        Runner runner(placed, {{"features", deviceBf16(withBatch(batch, inDims), 1, 1.0f)}}, /*inference=*/true);
                        runner.warm(4);
                        if (const std::optional<double> us = runner.gated(o.batches))
                            engine.network.push_back(us.value());
                    }
                    const std::shared_ptr<Impl::CustomLayer> layer = customLayerOf(placed, id);
                    if (layer == nullptr)
                        throw std::runtime_error("the layer did not stamp as a CustomLayer");
                    const std::shared_ptr<Impl::StampedExecutionPlan> plan = layer->stampedPlansForDiagnostics(/*evaluation=*/true).forward;
                    if (plan == nullptr)
                        throw std::runtime_error("the layer has no inference plan");
                    engine.plan.push_back(timePlan(plan, {}, o.runs, o.samples));
                    if (engine.stages.empty()) {
                        const std::vector<std::string> kinds = plan->stageKindNames();
                        for (size_t stage = 0; stage < plan->stageCountForDiagnostics(); ++stage)
                            engine.stages += (stage == 0 ? "" : ", ") + (stage < kinds.size() ? kinds[stage] : std::string("?")) + " " +
                                             fmt(timePlan(plan, {}, o.runs, o.samples, static_cast<int>(stage)));
                    }
                } catch (const std::exception& e) {
                    engine.failure = e.what();
                }
            }
        }
        for (const Engine& engine : engines) {
            if (!engine.failure.empty()) {
                std::printf("    %-10s refused or failed: %s\n", engine.name.c_str(), engine.failure.c_str());
                continue;
            }
            std::printf("    %-10s plan %8s us   network ", engine.name.c_str(), fmt(median(engine.plan)).c_str());
            if (engine.network.empty())
                std::printf("- (the gate opened early)");
            else
                std::printf("%8.1f us (%.1f to %.1f)", median(engine.network), *std::min_element(engine.network.begin(), engine.network.end()),
                            *std::max_element(engine.network.begin(), engine.network.end()));
            std::printf("   stages: %s\n", engine.stages.c_str());
        }
        const Engine &conv = engines[0], &gemm = engines[1];
        if (conv.failure.empty() && gemm.failure.empty() && !conv.plan.empty() && !gemm.plan.empty()) {
            std::printf("    gemm_bf16 against conv2d: plan %.2f", median(gemm.plan) / median(conv.plan));
            if (!conv.network.empty() && !gemm.network.empty())
                std::printf(", network %.2f", median(gemm.network) / median(conv.network));
            std::printf("\n");
        }
        std::fflush(stdout);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Norms (--norms): batch normalization by itself (cuDNN's calls and Thor's kernels), at the blocks' BatchNormalization shapes

// A cuDNN call's time a run, us (the same events, runs and samples as timePlan), or the status it refused with.
struct CudnnTiming {
    double us = std::nan("");
    std::string refused;
};

template <typename Call>
CudnnTiming timeCudnn(cudaStream_t stream, int runs, int samples, Call call) {
    CudnnTiming timing;
    const cudnnStatus_t first = call();
    if (first != CUDNN_STATUS_SUCCESS) {
        timing.refused = cudnnGetErrorString(first);
        return timing;
    }
    checkCuda(cudaStreamSynchronize(stream), "cudnn call");
    cudaEvent_t start = nullptr, stop = nullptr;
    checkCuda(cudaEventCreate(&start), "event");
    checkCuda(cudaEventCreate(&stop), "event");
    std::vector<double> perRun;
    for (int s = 0; s < samples; ++s) {
        checkCuda(cudaEventRecord(start, stream), "event record");
        for (int r = 0; r < runs; ++r)
            (void)call();
        checkCuda(cudaEventRecord(stop, stream), "event record");
        checkCuda(cudaEventSynchronize(stop), "event sync");
        float ms = 0.0f;
        checkCuda(cudaEventElapsedTime(&ms, start, stop), "elapsed");
        perRun.push_back(1000.0 * ms / runs);
    }
    (void)cudaEventDestroy(start);
    (void)cudaEventDestroy(stop);
    timing.us = median(perRun);
    return timing;
}

class DeviceBuffer {
   public:
    explicit DeviceBuffer(size_t bytes) : bytes(bytes) {
        if (bytes != 0)
            checkCuda(cudaMalloc(&pointer, bytes), "cudaMalloc");
    }
    ~DeviceBuffer() {
        if (pointer != nullptr)
            (void)cudaFree(pointer);
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    void* get() const { return pointer; }
    size_t size() const { return bytes; }

   private:
    void* pointer = nullptr;
    size_t bytes = 0;
};

// Fills a 16-bit buffer (BF16 or FP16) with a smooth pattern, or an FP32 one with a constant.
void fill16(const DeviceBuffer& buffer, bool bf16, uint64_t salt) {
    std::vector<uint16_t> host(buffer.size() / 2);
    for (size_t i = 0; i < host.size(); ++i) {
        const float v = std::sin(0.37f * static_cast<float>(i % 100003) + 1.3f * static_cast<float>(salt));
        if (bf16) {
            const __nv_bfloat16 b = __float2bfloat16(v);
            std::memcpy(&host[i], &b, 2);
        } else {
            const __half h = __float2half(v);
            std::memcpy(&host[i], &h, 2);
        }
    }
    checkCuda(cudaMemcpy(buffer.get(), host.data(), buffer.size(), cudaMemcpyHostToDevice), "fill");
}

void fillFloat(const DeviceBuffer& buffer, float value) {
    std::vector<float> host(buffer.size() / sizeof(float), value);
    checkCuda(cudaMemcpy(buffer.get(), host.data(), buffer.size(), cudaMemcpyHostToDevice), "fill");
}

void checkCudnn(cudnnStatus_t status, const char* what) {
    if (status != CUDNN_STATUS_SUCCESS)
        throw std::runtime_error(std::string(what) + ": " + cudnnGetErrorString(status));
}

// The blocks' BatchNormalization channel counts (each BN normalizes its convolution's output).
std::vector<uint64_t> batchNormChannels(const Options& o) {
    std::vector<uint64_t> channels;
    const auto add = [&](uint64_t c) {
        if (std::find(channels.begin(), channels.end(), c) == channels.end())
            channels.push_back(c);
    };
    for (const std::string& kind : o.blocks) {
        const uint64_t c = o.channels.at(kind);
        if (kind == "mobilenetv2") {
            add(c);
            add(6 * c);
        } else if (kind == "resnet50" || kind == "resnet50down") {
            add(c);
            add(4 * c);
        }
    }
    std::sort(channels.begin(), channels.end());
    return channels;
}

// Defined with the LayerNorm rows below.
Impl::Tensor deviceFloat(uint64_t count, float value, float step = 0.0f);
Impl::Tensor deviceEmpty(Impl::DataType dtype, const std::vector<uint64_t>& dims);
template <typename Call>
double timeOnStream(Stream& stream, int runs, int samples, Call call);

// A device buffer's 16-bit (BF16 or FP16) or FP32 values as floats.
std::vector<float> hostFloats(const void* device, size_t count, int kind /* 0 FP32, 1 BF16, 2 FP16 */) {
    std::vector<float> values(count);
    if (kind == 0) {
        checkCuda(cudaMemcpy(values.data(), device, count * 4, cudaMemcpyDeviceToHost), "copy");
        return values;
    }
    std::vector<uint16_t> raw(count);
    checkCuda(cudaMemcpy(raw.data(), device, count * 2, cudaMemcpyDeviceToHost), "copy");
    for (size_t i = 0; i < count; ++i) {
        if (kind == 1) {
            __nv_bfloat16 b;
            std::memcpy(&b, &raw[i], 2);
            values[i] = __bfloat162float(b);
        } else {
            __half h;
            std::memcpy(&h, &raw[i], 2);
            values[i] = __half2float(h);
        }
    }
    return values;
}

double maxAbsDiff(const std::vector<float>& a, const std::vector<float>& b) {
    double diff = 0.0;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i)
        diff = std::max(diff, std::fabs(static_cast<double>(a[i]) - b[i]));
    return diff;
}

// Thor's batch normalization kernels at one shape: the training forward, the backward and the inference forward, each
// alone (the plan's kernels) and with an activation as the kernels' epilogue (BatchNormEpilogueKernels:
// ReLU6 and swish as expressions, and z itself, which is the same code as the compiled kernels through NVRTC); then the
// differences from cuDNN's Ex results (runCudnnEx fills them).
template <typename RunCudnnEx>
void runThorBatchNorm(const Options& o, uint64_t rows, uint64_t c, bool bf16, const DeviceBuffer& x, const DeviceBuffer& dy,
                      size_t tensorBytes, RunCudnnEx runCudnnEx) {
    const Impl::DataType dtype = bf16 ? Impl::DataType::BF16 : Impl::DataType::FP16;
    const Impl::TensorPlacement gpu(Impl::TensorPlacement::MemDevices::GPU, 0);
    Stream stream(0);
    Impl::Tensor xT(gpu, Impl::TensorDescriptor(dtype, {rows, c})), dyT(gpu, Impl::TensorDescriptor(dtype, {rows, c}));
    Impl::Tensor yT(gpu, Impl::TensorDescriptor(dtype, {rows, c})), dxT(gpu, Impl::TensorDescriptor(dtype, {rows, c}));
    checkCuda(cudaMemcpy(xT.getMemPtr(), x.get(), tensorBytes, cudaMemcpyDeviceToDevice), "copy x");
    checkCuda(cudaMemcpy(dyT.getMemPtr(), dy.get(), tensorBytes, cudaMemcpyDeviceToDevice), "copy dy");
    const Impl::Tensor gamma = deviceFloat(c, 1.0f), beta = deviceFloat(c, 0.0f);
    Impl::Tensor runningMean = deviceFloat(c, 0.0f), runningVariance = deviceFloat(c, 1.0f);
    Impl::Tensor saveMean = deviceFloat(c, 0.0f), saveInvStd = deviceFloat(c, 0.0f);
    Impl::Tensor dGamma = deviceFloat(c, 0.0f), dBeta = deviceFloat(c, 0.0f);
    const Impl::BatchNormKernelPlan plan = Impl::planBatchNormKernels(dtype, rows, c, 0);
    const Impl::Tensor workspace = deviceEmpty(Impl::DataType::UINT8, {plan.workspaceBytes});
    const double bytes = static_cast<double>(tensorBytes);
    const auto line = [&](const char* name, double us, int tensors) {
        std::printf("    %-24s %9.1f us %7.2f TB/s\n", name, us, tensors * bytes / us / 1.0e6);
    };
    std::printf("    thor: %u blocks (%u row blocks of %lu rows x %u slices of %u packets)\n", plan.statsBlocks, plan.rowBlocks,
                plan.rowsPerBlock, plan.slices, plan.slicePackets);
    {
        const double fwd = timeOnStream(stream, o.runs, o.samples, [&] {
            Impl::launchBatchNormForwardTraining(plan, xT, yT, gamma, beta, runningMean, runningVariance, saveMean, saveInvStd, 0.1, 1.0e-5,
                                                 workspace, stream);
        });
        line("thor fwd_train", fwd, 2);
        const double bwd = timeOnStream(stream, o.runs, o.samples, [&] {
            Impl::launchBatchNormBackward(plan, xT, dyT, dxT, gamma, beta, saveMean, saveInvStd, dGamma, dBeta, workspace, stream);
        });
        line("thor bwd", bwd, 3);
        const double inf = timeOnStream(stream, o.runs, o.samples, [&] {
            Impl::launchBatchNormForwardInference(plan, xT, yT, gamma, beta, runningMean, runningVariance, 1.0e-5, workspace, stream);
        });
        line("thor fwd_infer", inf, 2);
    }
    // With an epilogue: the apply, the backward sums and the backward apply compiled with the activation's expression.
    const Impl::Expression z = Impl::Expression::input(Impl::kDirectConv1dEpilogueInput);
    const std::vector<std::pair<std::string, Impl::Expression>> epilogues = {{" + relu6", z.relu6()}, {" + swish", z.swish()}, {" (jit)", z}};
    for (const auto& [name, expression] : epilogues) {
        const Impl::BatchNormEpilogueKernels kernels(expression, dtype, plan.form, 0);
        const double fwd = timeOnStream(stream, o.runs, o.samples, [&] {
            kernels.forwardTraining(plan, xT, yT, gamma, beta, runningMean, runningVariance, saveMean, saveInvStd, 0.1, 1.0e-5, workspace,
                                    stream);
        });
        line(("thor fwd_train" + name).c_str(), fwd, 2);
        const double bwd = timeOnStream(stream, o.runs, o.samples, [&] {
            kernels.backward(plan, xT, dyT, dxT, gamma, beta, saveMean, saveInvStd, dGamma, dBeta, workspace, stream);
        });
        line(("thor bwd" + name).c_str(), bwd, 3);
        const double inf = timeOnStream(stream, o.runs, o.samples, [&] {
            kernels.forwardInference(plan, xT, yT, gamma, beta, runningMean, runningVariance, 1.0e-5, workspace, stream);
        });
        line(("thor fwd_infer" + name).c_str(), inf, 2);
        // A cached module (an earlier shape's) reads as 0.0 ms.
        std::printf("      thor%s kernels: apply %u registers, backward sums %u, backward apply %u; compiled in %.0f + %.0f + %.0f ms\n",
                    name.c_str(), kernels.applyKernel().registers_per_thread, kernels.backwardSumsKernel().registers_per_thread,
                    kernels.backwardApplyKernel().registers_per_thread, kernels.applyKernel().compiled ? kernels.applyKernel().compile_ms : 0.0,
                    kernels.backwardSumsKernel().compiled ? kernels.backwardSumsKernel().compile_ms : 0.0,
                    kernels.backwardApplyKernel().compiled ? kernels.backwardApplyKernel().compile_ms : 0.0);
    }
    // The element form on the same data (what a channel count no 16-byte packet takes, or a misaligned tensor, gets).
    const Impl::BatchNormKernelPlan elements = Impl::planBatchNormKernels(dtype, rows, c, 0, false);
    const Impl::Tensor elementWorkspace = deviceEmpty(Impl::DataType::UINT8, {elements.workspaceBytes});
    line("thor fwd_train elements",
         timeOnStream(stream, o.runs, o.samples, [&] {
             Impl::launchBatchNormForwardTraining(elements, xT, yT, gamma, beta, runningMean, runningVariance,
                                                  saveMean, saveInvStd, 0.1, 1.0e-5, elementWorkspace, stream);
         }),
         2);
    line("thor bwd elements",
         timeOnStream(stream, o.runs, o.samples, [&] {
             Impl::launchBatchNormBackward(elements, xT, dyT, dxT, gamma, beta, saveMean, saveInvStd, dGamma,
                                           dBeta, elementWorkspace, stream);
         }),
         3);
    line("thor fwd_infer elements",
         timeOnStream(stream, o.runs, o.samples, [&] {
             Impl::launchBatchNormForwardInference(elements, xT, yT, gamma, beta, runningMean, runningVariance,
                                                   1.0e-5, elementWorkspace, stream);
         }),
         2);

    if (o.bnSweep && bf16) {
        // The partition: slices of the channels of at most `slice` packets (so 256 / slice rows a step, and fewer row
        // blocks for more slices), `perSm` blocks an SM. us: the training forward, the backward, the inference forward,
        // and the inference forward with each row block's rows first to last.
        std::printf("    sweep (the rule's partition is the thor rows above):\n");
        std::vector<std::pair<uint32_t, uint32_t>> seen;
        for (const uint32_t perSm : {1u, 2u, 4u}) {
            for (const uint32_t slice : {1u, 2u, 4u, 8u, 16u, 32u}) {
                Impl::BatchNormKernelTuning tuning;
                tuning.slicePackets = slice;
                tuning.blocksPerMultiprocessor = perSm;
                const Impl::BatchNormKernelPlan swept = Impl::planBatchNormKernels(dtype, rows, c, 0, true, tuning);
                const std::pair<uint32_t, uint32_t> key{swept.slices, swept.rowBlocks};
                if (std::find(seen.begin(), seen.end(), key) != seen.end())
                    continue;  // the same partition as an earlier line
                seen.push_back(key);
                tuning.applyInOrder = true;
                const Impl::BatchNormKernelPlan inOrder = Impl::planBatchNormKernels(dtype, rows, c, 0, true, tuning);
                const Impl::Tensor sweptWorkspace = deviceEmpty(Impl::DataType::UINT8, {swept.workspaceBytes});
                const double fwd = timeOnStream(stream, o.runs, o.samples, [&] {
                    Impl::launchBatchNormForwardTraining(swept, xT, yT, gamma, beta, runningMean,
                                                         runningVariance, saveMean, saveInvStd, 0.1, 1.0e-5, sweptWorkspace, stream);
                });
                const double bwd = timeOnStream(stream, o.runs, o.samples, [&] {
                    Impl::launchBatchNormBackward(swept, xT, dyT, dxT, gamma, beta, saveMean, saveInvStd,
                                                  dGamma, dBeta, sweptWorkspace, stream);
                });
                const double inf = timeOnStream(stream, o.runs, o.samples, [&] {
                    Impl::launchBatchNormForwardInference(swept, xT, yT, gamma, beta, runningMean,
                                                          runningVariance, 1.0e-5, sweptWorkspace, stream);
                });
                const double infInOrder = timeOnStream(stream, o.runs, o.samples, [&] {
                    Impl::launchBatchNormForwardInference(inOrder, xT, yT, gamma, beta, runningMean,
                                                          runningVariance, 1.0e-5, sweptWorkspace, stream);
                });
                std::printf("      slices of %2u packets, %u an SM: %4u row blocks of %6lu rows x %3u slices   fwd_train %7.1f   bwd %7.1f   "
                            "fwd_infer %7.1f   fwd_infer in order %7.1f\n",
                            swept.slicePackets, perSm, swept.rowBlocks, swept.rowsPerBlock, swept.slices, fwd, bwd, inf, infInOrder);
            }
        }
    }

    // Against cuDNN's Ex calls, no activation: y, the saved and running statistics (one update from mean 0 and variance
    // 1, in both), dx, dscale and dbias.
    runningMean = deviceFloat(c, 0.0f);
    runningVariance = deviceFloat(c, 1.0f);
    Impl::launchBatchNormForwardTraining(plan, xT, yT, gamma, beta, runningMean, runningVariance, saveMean,
                                         saveInvStd, 0.1, 1.0e-5, workspace, stream);
    Impl::launchBatchNormBackward(plan, xT, dyT, dxT, gamma, beta, saveMean, saveInvStd, dGamma, dBeta,
                                  workspace, stream);
    stream.synchronize();
    DeviceBuffer yEx(tensorBytes), dxEx(tensorBytes), meanEx(c * 4), invEx(c * 4), dScaleEx(c * 4), dBiasEx(c * 4), runMeanEx(c * 4),
        runVarEx(c * 4);
    runCudnnEx(yEx, meanEx, invEx, dxEx, dScaleEx, dBiasEx, runMeanEx, runVarEx);
    const int kind = bf16 ? 1 : 2;
    const size_t n = rows * c;
    const std::vector<float> dScaleCudnn = hostFloats(dScaleEx.get(), c, 0), dBiasCudnn = hostFloats(dBiasEx.get(), c, 0);
    double dScaleScale = 1.0, dBiasScale = 1.0;
    for (size_t i = 0; i < c; ++i) {
        dScaleScale = std::max(dScaleScale, std::fabs(static_cast<double>(dScaleCudnn[i])));
        dBiasScale = std::max(dBiasScale, std::fabs(static_cast<double>(dBiasCudnn[i])));
    }
    const auto relativeDiff = [&](const Impl::Tensor& thor, const DeviceBuffer& cudnn) {
        const std::vector<float> a = hostFloats(thor.getMemPtr(), c, 0), b = hostFloats(cudnn.get(), c, 0);
        double rel = 0.0;
        for (size_t i = 0; i < c; ++i)
            rel = std::max(rel, std::fabs(static_cast<double>(a[i]) - b[i]) / std::max(1e-6, std::fabs(static_cast<double>(b[i]))));
        return rel;
    };
    // The saved and running means as absolute differences: the test data's means are near 0.
    std::printf("    thor vs cuDNN Ex: y max |diff| %.4f, mean %.2e, inv std %.2e (relative), running mean %.2e, running variance %.2e "
                "(relative), dx %.4f, dscale %.2e, dbias %.2e (relative to the largest)\n",
                maxAbsDiff(hostFloats(yT.getMemPtr(), n, kind), hostFloats(yEx.get(), n, kind)),
                maxAbsDiff(hostFloats(saveMean.getMemPtr(), c, 0), hostFloats(meanEx.get(), c, 0)),
                [&] {
                    const std::vector<float> a = hostFloats(saveInvStd.getMemPtr(), c, 0), b = hostFloats(invEx.get(), c, 0);
                    double rel = 0.0;
                    for (size_t i = 0; i < c; ++i)
                        rel = std::max(rel, std::fabs(static_cast<double>(a[i]) - b[i]) / std::max(1e-30, std::fabs(static_cast<double>(b[i]))));
                    return rel;
                }(),
                maxAbsDiff(hostFloats(runningMean.getMemPtr(), c, 0), hostFloats(runMeanEx.get(), c, 0)),
                relativeDiff(runningVariance, runVarEx),
                maxAbsDiff(hostFloats(dxT.getMemPtr(), n, kind), hostFloats(dxEx.get(), n, kind)),
                maxAbsDiff(hostFloats(dGamma.getMemPtr(), c, 0), dScaleCudnn) / dScaleScale,
                maxAbsDiff(hostFloats(dBeta.getMemPtr(), c, 0), dBiasCudnn) / dBiasScale);
}

void runNorms(const Options& o) {
    const uint64_t rows = o.batch * o.size * o.size;
    std::printf("\nBatchNormalization by itself, cuDNN's calls and Thor's kernels: [%lu, %lu, %lu, C] NHWC (rows %lu), FP32 scale, bias "
                "and statistics; us a call (warm)\n",
                o.batch,
                o.size,
                o.size,
                rows);
    std::printf("TB/s from the bytes a call cannot avoid: forward x and y, backward x, dy and dx (one pass each)\n");
    std::printf("Thor's layer runs Thor's kernels (the thor rows: the packet form here; the element form is what a channel count no "
                "16-byte packet takes gets). cuDNN's rows are for comparison.\n");

    cudaStream_t stream = nullptr;
    checkCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream");
    cudnnHandle_t handle = nullptr;
    checkCudnn(cudnnCreate(&handle), "cudnnCreate");
    checkCudnn(cudnnSetStream(handle, stream), "cudnnSetStream");

    const float one = 1.0f, zero = 0.0f;
    const double epsilon = 1.0e-5, factor = 0.1;

    for (const uint64_t c : batchNormChannels(o)) {
        for (const bool bf16 : {true, false}) {
            const cudnnDataType_t dtype = bf16 ? CUDNN_DATA_BFLOAT16 : CUDNN_DATA_HALF;
            const size_t tensorBytes = static_cast<size_t>(rows * c * 2);
            DeviceBuffer x(tensorBytes), y(tensorBytes), dy(tensorBytes), dx(tensorBytes);
            fill16(x, bf16, 1);
            fill16(dy, bf16, 2);
            DeviceBuffer scale(c * 4), bias(c * 4), runningMean(c * 4), runningVariance(c * 4), saveMean(c * 4),
                saveInvVariance(c * 4), dScale(c * 4), dBias(c * 4);
            fillFloat(scale, 1.0f);
            fillFloat(bias, 0.0f);
            fillFloat(runningMean, 0.0f);
            fillFloat(runningVariance, 1.0f);

            cudnnTensorDescriptor_t xDesc = nullptr, paramDesc = nullptr;
            checkCudnn(cudnnCreateTensorDescriptor(&xDesc), "descriptor");
            checkCudnn(cudnnCreateTensorDescriptor(&paramDesc), "descriptor");
            const int dims[4] = {static_cast<int>(o.batch), static_cast<int>(c), static_cast<int>(o.size), static_cast<int>(o.size)};
            checkCudnn(cudnnSetTensorNdDescriptorEx(xDesc, CUDNN_TENSOR_NHWC, dtype, 4, dims), "x descriptor");
            checkCudnn(cudnnDeriveBNTensorDescriptor(paramDesc, xDesc, CUDNN_BATCHNORM_SPATIAL), "parameter descriptor");

            const auto forwardTraining = [&](cudnnBatchNormMode_t mode) {
                return cudnnBatchNormalizationForwardTraining(handle, mode, &one, &zero, xDesc, x.get(), xDesc, y.get(), paramDesc,
                                                              scale.get(), bias.get(), factor, runningMean.get(), runningVariance.get(),
                                                              epsilon, saveMean.get(), saveInvVariance.get());
            };
            const auto backward = [&](cudnnBatchNormMode_t mode) {
                return cudnnBatchNormalizationBackward(handle, mode, &one, &zero, &one, &zero, xDesc, x.get(), xDesc, dy.get(), xDesc,
                                                       dx.get(), paramDesc, scale.get(), dScale.get(), dBias.get(), epsilon,
                                                       saveMean.get(), saveInvVariance.get());
            };

            struct Row {
                std::string name;
                CudnnTiming timing;
                int tensors;
            };
            std::vector<Row> rowsOut;
            rowsOut.push_back({"fwd_train SPATIAL", timeCudnn(stream, o.runs, o.samples, [&] { return forwardTraining(CUDNN_BATCHNORM_SPATIAL); }), 2});
            rowsOut.push_back({"bwd SPATIAL", timeCudnn(stream, o.runs, o.samples, [&] { return backward(CUDNN_BATCHNORM_SPATIAL); }), 3});
            rowsOut.push_back({"fwd_train PERSISTENT",
                               timeCudnn(stream, o.runs, o.samples, [&] { return forwardTraining(CUDNN_BATCHNORM_SPATIAL_PERSISTENT); }),
                               2});
            rowsOut.push_back(
                {"bwd PERSISTENT", timeCudnn(stream, o.runs, o.samples, [&] { return backward(CUDNN_BATCHNORM_SPATIAL_PERSISTENT); }), 3});

            // The Ex calls (batch normalization alone, no add or activation), with their workspace and reserve.
            const cudnnBatchNormMode_t persistent = CUDNN_BATCHNORM_SPATIAL_PERSISTENT;
            size_t forwardWorkspaceBytes = 0, backwardWorkspaceBytes = 0, reserveBytes = 0;
            cudnnStatus_t sizes = cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize(
                handle, persistent, CUDNN_BATCHNORM_OPS_BN, xDesc, nullptr, xDesc, paramDesc, nullptr, &forwardWorkspaceBytes);
            if (sizes == CUDNN_STATUS_SUCCESS)
                sizes = cudnnGetBatchNormalizationTrainingExReserveSpaceSize(handle, persistent, CUDNN_BATCHNORM_OPS_BN, nullptr, xDesc,
                                                                             &reserveBytes);
            if (sizes == CUDNN_STATUS_SUCCESS)
                sizes = cudnnGetBatchNormalizationBackwardExWorkspaceSize(handle, persistent, CUDNN_BATCHNORM_OPS_BN, xDesc, xDesc,
                                                                           xDesc, nullptr, xDesc, paramDesc, nullptr,
                                                                           &backwardWorkspaceBytes);
            if (sizes != CUDNN_STATUS_SUCCESS) {
                rowsOut.push_back({"fwd_train_ex PERSISTENT", CudnnTiming{std::nan(""), std::string("sizes: ") + cudnnGetErrorString(sizes)}, 2});
                rowsOut.push_back({"bwd_ex PERSISTENT", CudnnTiming{std::nan(""), std::string("sizes: ") + cudnnGetErrorString(sizes)}, 3});
            } else {
                // A workspace may not be null for the fast path: at least a byte each.
                DeviceBuffer forwardWorkspace(std::max<size_t>(forwardWorkspaceBytes, 256));
                DeviceBuffer backwardWorkspace(std::max<size_t>(backwardWorkspaceBytes, 256));
                DeviceBuffer reserve(std::max<size_t>(reserveBytes, 256));
                rowsOut.push_back({"fwd_train_ex PERSISTENT", timeCudnn(stream, o.runs, o.samples, [&] {
                                       return cudnnBatchNormalizationForwardTrainingEx(
                                           handle, persistent, CUDNN_BATCHNORM_OPS_BN, &one, &zero, xDesc, x.get(), nullptr, nullptr,
                                           xDesc, y.get(), paramDesc, scale.get(), bias.get(), factor, runningMean.get(),
                                           runningVariance.get(), epsilon, saveMean.get(), saveInvVariance.get(), nullptr,
                                           forwardWorkspace.get(), forwardWorkspaceBytes, reserve.get(), reserveBytes);
                                   }),
                                   2});
                rowsOut.push_back({"bwd_ex PERSISTENT", timeCudnn(stream, o.runs, o.samples, [&] {
                                       return cudnnBatchNormalizationBackwardEx(
                                           handle, persistent, CUDNN_BATCHNORM_OPS_BN, &one, &zero, &one, &zero, xDesc, x.get(), xDesc,
                                           y.get(), xDesc, dy.get(), nullptr, nullptr, xDesc, dx.get(), paramDesc, scale.get(),
                                           bias.get(), dScale.get(), dBias.get(), epsilon, saveMean.get(), saveInvVariance.get(),
                                           nullptr, backwardWorkspace.get(), backwardWorkspaceBytes, reserve.get(), reserveBytes);
                                   }),
                                   3});
            }
            rowsOut.push_back({"fwd_infer SPATIAL", timeCudnn(stream, o.runs, o.samples, [&] {
                                   return cudnnBatchNormalizationForwardInference(handle, CUDNN_BATCHNORM_SPATIAL, &one, &zero, xDesc,
                                                                                  x.get(), xDesc, y.get(), paramDesc, scale.get(),
                                                                                  bias.get(), runningMean.get(), runningVariance.get(),
                                                                                  epsilon);
                               }),
                               2});

            std::printf("  C %-4lu %s\n", c, bf16 ? "BF16" : "FP16");
            for (const Row& row : rowsOut) {
                if (!row.timing.refused.empty()) {
                    std::printf("    %-24s refused: %s\n", row.name.c_str(), row.timing.refused.c_str());
                    continue;
                }
                const double bytes = static_cast<double>(row.tensors) * static_cast<double>(tensorBytes);
                std::printf("    %-24s %9.1f us %7.2f TB/s\n", row.name.c_str(), row.timing.us, bytes / row.timing.us / 1.0e6);
            }
            std::fflush(stdout);

            // Thor's batch normalization kernels (BatchNormKernels.h): alone and with an epilogue, then their results
            // against cuDNN's Ex calls (no activation) on the same x, dy, scale 1 and bias 0.
            try {
                runThorBatchNorm(o, rows, c, bf16, x, dy, tensorBytes, [&](DeviceBuffer& yEx, DeviceBuffer& meanEx, DeviceBuffer& invEx,
                                                                           DeviceBuffer& dxEx, DeviceBuffer& dScaleEx, DeviceBuffer& dBiasEx,
                                                                           DeviceBuffer& runMeanEx, DeviceBuffer& runVarEx) {
                    fillFloat(runMeanEx, 0.0f);
                    fillFloat(runVarEx, 1.0f);
                    // cuDNN's Ex forward and backward once, into the given buffers.
                    size_t fwdBytes = 0, bwdBytes = 0, resBytes = 0;
                    checkCudnn(cudnnGetBatchNormalizationForwardTrainingExWorkspaceSize(handle, persistent, CUDNN_BATCHNORM_OPS_BN, xDesc,
                                                                                         nullptr, xDesc, paramDesc, nullptr, &fwdBytes),
                               "Ex sizes");
                    checkCudnn(cudnnGetBatchNormalizationTrainingExReserveSpaceSize(handle, persistent, CUDNN_BATCHNORM_OPS_BN, nullptr,
                                                                                    xDesc, &resBytes),
                               "Ex sizes");
                    checkCudnn(cudnnGetBatchNormalizationBackwardExWorkspaceSize(handle, persistent, CUDNN_BATCHNORM_OPS_BN, xDesc, xDesc,
                                                                                  xDesc, nullptr, xDesc, paramDesc, nullptr, &bwdBytes),
                               "Ex sizes");
                    DeviceBuffer fwdWorkspace(std::max<size_t>(fwdBytes, 256)), bwdWorkspace(std::max<size_t>(bwdBytes, 256)),
                        reserve(std::max<size_t>(resBytes, 256));
                    checkCudnn(cudnnBatchNormalizationForwardTrainingEx(handle, persistent, CUDNN_BATCHNORM_OPS_BN, &one, &zero, xDesc,
                                                                        x.get(), nullptr, nullptr, xDesc, yEx.get(), paramDesc, scale.get(),
                                                                        bias.get(), factor, runMeanEx.get(), runVarEx.get(),
                                                                        epsilon, meanEx.get(), invEx.get(), nullptr, fwdWorkspace.get(),
                                                                        fwdBytes, reserve.get(), resBytes),
                               "Ex forward");
                    checkCudnn(cudnnBatchNormalizationBackwardEx(handle, persistent, CUDNN_BATCHNORM_OPS_BN, &one, &zero, &one, &zero,
                                                                 xDesc, x.get(), xDesc, yEx.get(), xDesc, dy.get(), nullptr, nullptr, xDesc,
                                                                 dxEx.get(), paramDesc, scale.get(), bias.get(), dScaleEx.get(),
                                                                 dBiasEx.get(), epsilon, meanEx.get(), invEx.get(), nullptr,
                                                                 bwdWorkspace.get(), bwdBytes, reserve.get(), resBytes),
                               "Ex backward");
                    checkCuda(cudaStreamSynchronize(stream), "Ex sync");
                });
            } catch (const std::exception& e) {
                std::printf("    thor failed: %s\n", e.what());
            }
            std::fflush(stdout);
            (void)cudnnDestroyTensorDescriptor(xDesc);
            (void)cudnnDestroyTensorDescriptor(paramDesc);
        }
    }
    (void)cudnnDestroy(handle);
    (void)cudaStreamDestroy(stream);
}

// LayerNorm (--norms): Thor's LayerNorm kernels by themselves, forward and backward

// value + step * (i mod 7) at element i: a constant, or a pattern that shows a channel read at the wrong index.
Impl::Tensor deviceFloat(uint64_t count, float value, float step) {
    Impl::Tensor host(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::CPU), Impl::TensorDescriptor(Impl::DataType::FP32, {count}));
    float* p = host.getMemPtr<float>();
    for (uint64_t i = 0; i < count; ++i) p[i] = value + step * static_cast<float>(i % 7);
    Impl::Tensor device(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::GPU, 0), host.getDescriptor());
    Stream stream(0);
    device.copyFromAsync(host, stream);
    stream.synchronize();
    return device;
}

Impl::Tensor deviceEmpty(Impl::DataType dtype, const std::vector<uint64_t>& dims) {
    return Impl::Tensor(Impl::TensorPlacement(Impl::TensorPlacement::MemDevices::GPU, 0), Impl::TensorDescriptor(dtype, dims));
}

// A call's time on a Thor stream, us: runs back-to-back calls between two events, median of samples.
template <typename Call>
double timeOnStream(Stream& stream, int runs, int samples, Call call) {
    call();
    stream.synchronize();
    std::vector<double> perRun;
    for (int s = 0; s < samples; ++s) {
        Event start = stream.putEvent(true);
        for (int r = 0; r < runs; ++r)
            call();
        Event stop = stream.putEvent(true, true);
        perRun.push_back(1000.0 * stop.synchronizeAndReportElapsedTimeInMilliseconds(start) / runs);
    }
    return median(perRun);
}

void runLayerNorms(const Options& o) {
    std::vector<std::pair<uint64_t, uint64_t>> shapes;  // rows, hidden
    if (o.channels.count("convnext"))
        shapes.push_back({o.batch * o.size * o.size, o.channels.at("convnext")});
    for (const auto& shape : std::vector<std::pair<uint64_t, uint64_t>>{{50176, 384}, {16384, 1024}, {8192, 4096}})
        if (std::find(shapes.begin(), shapes.end(), shape) == shapes.end())
            shapes.push_back(shape);

    std::printf("\nLayerNorm by itself (Thor's kernels; cuDNN's LayerNorm is no longer in Thor): [rows, hidden] BF16, FP32 scale "
                "and bias; us a call (warm: at these sizes the operands of all but hidden 4096 stay in L2, so a rate above the "
                "DRAM's 1.8 TB/s is the cache's). TB/s from x and y (forward), x, dy and dx (backward)\n");
    Stream stream(0);
    for (const auto& [rows, hidden] : shapes) {
        const Impl::Tensor x = deviceBf16({rows, hidden}, 1, 1.0f);
        const Impl::Tensor dy = deviceBf16({rows, hidden}, 2, 0.5f);
        Impl::Tensor y = deviceEmpty(Impl::DataType::BF16, {rows, hidden});
        const Impl::Tensor dx = deviceEmpty(Impl::DataType::BF16, {rows, hidden});
        const Impl::Tensor scale = deviceFloat(hidden, 0.9f, 0.05f), bias = deviceFloat(hidden, -0.1f, 0.03f);
        const Impl::Tensor dscale = deviceFloat(hidden, 0.0f), dbias = deviceFloat(hidden, 0.0f);
        const Impl::Tensor mean = deviceEmpty(Impl::DataType::FP32, {rows}), invStd = deviceEmpty(Impl::DataType::FP32, {rows});
        const double tensorBytes = 2.0 * static_cast<double>(rows) * static_cast<double>(hidden);
        const Impl::NormForwardKernel forward(x, y, scale, bias, hidden);
        const char* forms[] = {"row packets", "block packets", "warp elements", "block elements", "wide packets"};
        std::printf("  rows %lu, hidden %lu (forward form: %s)\n",
                    rows,
                    hidden,
                    forms[static_cast<int>(forward.form())]);
        try {
            for (const bool training : {true, false}) {
                const std::optional<Impl::Tensor> meanOut = training ? std::optional<Impl::Tensor>(mean) : std::nullopt;
                const std::optional<Impl::Tensor> invStdOut = training ? std::optional<Impl::Tensor>(invStd) : std::nullopt;
                const double us = timeOnStream(stream, o.runs, o.samples, [&] {
                    forward.launch(x, y, scale, bias, meanOut, invStdOut, rows, rows, true, 1.0e-5, stream);
                });
                std::printf("    %-9s %9.1f us %6.2f TB/s\n", training ? "fwd_train" : "fwd_infer", us, 2.0 * tensorBytes / us / 1.0e6);
            }
            // The backward reads the statistics the training forward above wrote.
            const Impl::PackedLayerNormBackwardPlan plan = Impl::planPackedLayerNormBackward(Impl::DataType::BF16, rows, hidden, 0);
            const Impl::Tensor workspace = deviceEmpty(Impl::DataType::UINT8, {std::max<uint64_t>(plan.workspaceBytes, 256)});
            const double us = timeOnStream(stream, o.runs, o.samples, [&] {
                Impl::launchPackedLayerNormBackwardActivePrefix(
                    plan, x, scale, dy, mean, invStd, dx, dscale, dbias, workspace, rows, stream.getStream());
            });
            std::printf("    %-9s %9.1f us %6.2f TB/s\n", "bwd", us, 3.0 * tensorBytes / us / 1.0e6);
        } catch (const std::exception& e) {
            std::printf("    failed: %s\n", e.what());
        }
        std::fflush(stdout);
    }
}

// The norms Thor still runs on cuDNN (RMSNorm, AdaptiveLayerNorm, InstanceNorm), at shapes from the models that use
// them, each beside the Thor kernel that moves the same bytes: LayerNorm (Thor's) for RMSNorm and AdaptiveLayerNorm,
// BatchNorm (Thor's, on the same [N * spatial, C] rows) for InstanceNorm. Not the same arithmetic: a floor for what a
// Thor kernel of that norm would take, with a statistic or two more or fewer. BF16 data, FP32 parameters.
namespace othernorms {

void line(const char* label, double us, double bytes, const char* note = "") {
    std::printf("    %-30s %9.1f us %6.2f TB/s%s\n", label, us, bytes / us / 1.0e6, note);
}

// Thor's LayerNorm at [rows, hidden]: the training forward, the inference forward and the backward.
void thorLayerNorm(const Options& o, Stream& stream, uint64_t rows, uint64_t hidden, double tensorBytes) {
    const Impl::Tensor x = deviceBf16({rows, hidden}, 1, 1.0f), dy = deviceBf16({rows, hidden}, 2, 0.5f);
    Impl::Tensor y = deviceEmpty(Impl::DataType::BF16, {rows, hidden});
    const Impl::Tensor dx = deviceEmpty(Impl::DataType::BF16, {rows, hidden});
    const Impl::Tensor scale = deviceFloat(hidden, 0.9f, 0.05f), bias = deviceFloat(hidden, -0.1f, 0.03f);
    const Impl::Tensor dscale = deviceFloat(hidden, 0.0f), dbias = deviceFloat(hidden, 0.0f);
    const Impl::Tensor mean = deviceEmpty(Impl::DataType::FP32, {rows}), invStd = deviceEmpty(Impl::DataType::FP32, {rows});
    const Impl::NormForwardKernel forward(x, y, scale, bias, hidden);
    for (const bool training : {true, false}) {
        const std::optional<Impl::Tensor> meanOut = training ? std::optional<Impl::Tensor>(mean) : std::nullopt;
        const std::optional<Impl::Tensor> invStdOut = training ? std::optional<Impl::Tensor>(invStd) : std::nullopt;
        const double us = timeOnStream(stream, o.runs, o.samples, [&] {
            forward.launch(x, y, scale, bias, meanOut, invStdOut, rows, rows, true, 1.0e-5, stream);
        });
        line(training ? "thor LayerNorm fwd_train" : "thor LayerNorm fwd_infer", us, 2.0 * tensorBytes);
    }
    const Impl::PackedLayerNormBackwardPlan plan = Impl::planPackedLayerNormBackward(Impl::DataType::BF16, rows, hidden, 0);
    const Impl::Tensor workspace = deviceEmpty(Impl::DataType::UINT8, {std::max<uint64_t>(plan.workspaceBytes, 256)});
    const double us = timeOnStream(stream, o.runs, o.samples, [&] {
        Impl::launchPackedLayerNormBackwardActivePrefix(plan, x, scale, dy, mean, invStd, dx, dscale, dbias, workspace, rows, stream.getStream());
    });
    line("thor LayerNorm bwd", us, 3.0 * tensorBytes);
}

// Thor's norm kernels at [samples * rowsPerSample, hidden]: RMSNorm (centered false, no bias; one sample) or
// AdaptiveLayerNorm (a scale and bias row a sample). The training forward, the inference forward and the backward.
void thorNorm(const Options& o, Stream& stream, const char* name, uint64_t samples, uint64_t rowsPerSample, uint64_t hidden, bool centered,
              double tensorBytes) {
    const uint64_t rows = samples * rowsPerSample;
    const Impl::Tensor x = deviceBf16({rows, hidden}, 1, 1.0f), dy = deviceBf16({rows, hidden}, 2, 0.5f);
    Impl::Tensor y = deviceEmpty(Impl::DataType::BF16, {rows, hidden});
    const Impl::Tensor dx = deviceEmpty(Impl::DataType::BF16, {rows, hidden});
    const Impl::Tensor scale = deviceFloat(samples * hidden, 0.9f, 0.05f), dscale = deviceFloat(samples * hidden, 0.0f);
    const std::optional<Impl::Tensor> bias = centered ? std::optional<Impl::Tensor>(deviceFloat(samples * hidden, -0.1f, 0.03f)) : std::nullopt;
    const std::optional<Impl::Tensor> dbias = centered ? std::optional<Impl::Tensor>(deviceFloat(samples * hidden, 0.0f)) : std::nullopt;
    const Impl::Tensor mean = deviceEmpty(Impl::DataType::FP32, {rows}), invStd = deviceEmpty(Impl::DataType::FP32, {rows});
    const std::optional<Impl::Tensor> meanIn = centered ? std::optional<Impl::Tensor>(mean) : std::nullopt;
    const Impl::NormForwardKernel forward(x, y, scale, bias, hidden);
    char label[64];
    for (const bool training : {true, false}) {
        const std::optional<Impl::Tensor> meanOut = training ? meanIn : std::nullopt;
        const std::optional<Impl::Tensor> invStdOut = training ? std::optional<Impl::Tensor>(invStd) : std::nullopt;
        const double us = timeOnStream(stream, o.runs, o.samples, [&] {
            forward.launch(x, y, scale, bias, meanOut, invStdOut, rows, rowsPerSample, centered, 1.0e-5, stream);
        });
        std::snprintf(label, sizeof(label), "thor %s %s", name, training ? "fwd_train" : "fwd_infer");
        line(label, us, 2.0 * tensorBytes);
    }
    const Impl::PackedLayerNormBackwardPlan plan = Impl::planPackedNormBackward(Impl::DataType::BF16, samples, rowsPerSample, hidden, 0);
    const Impl::Tensor workspace = deviceEmpty(Impl::DataType::UINT8, {std::max<uint64_t>(plan.workspaceBytes, 256)});
    const double us = timeOnStream(stream, o.runs, o.samples, [&] {
        Impl::launchPackedNormBackward(plan, x, scale, dy, meanIn, invStd, dx, dscale, dbias, workspace, stream.getStream());
    });
    std::snprintf(label, sizeof(label), "thor %s bwd", name);
    const Impl::PackedLayerNormBackwardLaunchShape shape = Impl::packedLayerNormBackwardLaunchShape(plan, rowsPerSample);
    char note[96];
    std::snprintf(note, sizeof(note), " (%u blocks a sample x %u samples, %u rows a block at once)", shape.blocks, plan.samples, plan.groups);
    line(label, us, 3.0 * tensorBytes, note);
}

void rmsNorm(const Options& o, Stream& stream) {
    std::printf("\nRMSNorm on Thor's kernels (what Thor's RMSNorm layer runs) beside Thor's LayerNorm at the same shape: [rows, "
                "hidden] BF16, FP32 scale; us a call (warm; a tensor under the 96 MB L2 is read at the cache's rate). TB/s from x "
                "and y (forward), x, dy and dx (backward)\n");
    for (const auto& [rows, hidden] :
         std::vector<std::pair<uint64_t, uint64_t>>{{50176, 384}, {16384, 1024}, {8192, 2048}, {8192, 4096}, {32768, 4096}}) {
        const double tensorBytes = 2.0 * static_cast<double>(rows) * static_cast<double>(hidden);
        std::printf("  rows %lu, hidden %lu (%.0f MB a tensor)\n", rows, hidden, tensorBytes / 1.0e6);
        try {
            thorNorm(o, stream, "RMSNorm", 1, rows, hidden, false, tensorBytes);
            thorLayerNorm(o, stream, rows, hidden, tensorBytes);
        } catch (const std::exception& e) {
            std::printf("    failed: %s\n", e.what());
        }
        std::fflush(stdout);
    }
}

void adaptiveLayerNorm(const Options& o, Stream& stream) {
    std::printf("\nAdaptiveLayerNorm on Thor's kernels (what Thor's layer runs; a scale and bias per sample) beside Thor's "
                "LayerNorm on the same rows: [batch, tokens, hidden] BF16, FP32 scale and bias; us a call (warm). TB/s from x and y "
                "(forward), x, dy and dx (backward)\n");
    struct Shape {
        uint64_t batch, tokens, hidden;
    };
    for (const Shape& shape : std::vector<Shape>{{32, 256, 1152}, {8, 4096, 1152}, {64, 1024, 768}}) {
        const uint64_t rows = shape.batch * shape.tokens;
        const double tensorBytes = 2.0 * static_cast<double>(rows) * static_cast<double>(shape.hidden);
        std::printf("  batch %lu, tokens %lu, hidden %lu (%.0f MB a tensor)\n", shape.batch, shape.tokens, shape.hidden, tensorBytes / 1.0e6);
        try {
            thorNorm(o, stream, "AdaptiveLayerNorm", shape.batch, shape.tokens, shape.hidden, true, tensorBytes);
            thorLayerNorm(o, stream, rows, shape.hidden, tensorBytes);
        } catch (const std::exception& e) {
            std::printf("    failed: %s\n", e.what());
        }
        std::fflush(stdout);
    }
}

void instanceNorm(const Options& o, Stream& stream) {
    std::printf("\nInstanceNorm (statistics per sample and channel): Thor's (the batch normalization kernels with a statistic a "
                "sample and channel) and Thor's BatchNorm on the same [N * spatial, C] rows (statistics per channel: the same bytes): "
                "channels-last BF16, FP32 scale and bias; us a call (warm). TB/s from x and y (forward), x, dy and dx (backward)\n");
    struct Shape {
        uint64_t batch, spatial, channels;
        const char* what;
    };
    for (const Shape& shape : std::vector<Shape>{{16, 128 * 128, 64, "128x128"},
                                                 {16, 64 * 64, 256, "64x64"},
                                                 {8, 256 * 256, 64, "256x256"},
                                                 {64, 56 * 56, 256, "56x56"}}) {
        const uint64_t rows = shape.batch * shape.spatial;
        const double tensorBytes = 2.0 * static_cast<double>(rows) * static_cast<double>(shape.channels);
        std::printf("  N %lu, %s, C %lu (%.0f MB a tensor)\n", shape.batch, shape.what, shape.channels, tensorBytes / 1.0e6);
        try {
            const Impl::Tensor x = deviceBf16({rows, shape.channels}, 1, 1.0f), dy = deviceBf16({rows, shape.channels}, 2, 0.5f);
            Impl::Tensor y = deviceEmpty(Impl::DataType::BF16, {rows, shape.channels});
            const Impl::Tensor dx = deviceEmpty(Impl::DataType::BF16, {rows, shape.channels});
            const Impl::Tensor scale = deviceFloat(shape.channels, 0.9f, 0.05f), bias = deviceFloat(shape.channels, -0.1f, 0.03f);
            Impl::Tensor dscale = deviceFloat(shape.channels, 0.0f), dbias = deviceFloat(shape.channels, 0.0f);
            const uint64_t stats = shape.batch * shape.channels;
            // Thor's instance normalization (what the layer runs since patch 2405): the batch normalization kernels with a
            // statistic a sample and channel.
            {
                const Impl::BatchNormKernelPlan plan =
                    Impl::planInstanceNormKernels(Impl::DataType::BF16, shape.batch, shape.spatial, shape.channels, 0);
                const Impl::Tensor workspace = deviceEmpty(Impl::DataType::UINT8, {std::max<uint64_t>(plan.workspaceBytes, 256)});
                Impl::Tensor saveMean = deviceEmpty(Impl::DataType::FP32, {stats}), saveInvStd = deviceEmpty(Impl::DataType::FP32, {stats});
                const double forward = timeOnStream(stream, o.runs, o.samples, [&] {
                    Impl::launchInstanceNormForward(plan, x, y, scale, bias, saveMean, saveInvStd, 1.0e-5, workspace, stream);
                });
                line("thor InstanceNorm fwd", forward, 2.0 * tensorBytes, " (training and inference alike)");
                const double backward = timeOnStream(stream, o.runs, o.samples, [&] {
                    Impl::launchBatchNormBackward(plan, x, dy, dx, scale, bias, saveMean, saveInvStd, dscale, dbias, workspace, stream);
                });
                line("thor InstanceNorm bwd", backward, 3.0 * tensorBytes);
                std::printf("      thor InstanceNorm: %u blocks a sample (%u row blocks of %lu rows x %u slices of %u packets)\n",
                            plan.statsBlocks, plan.rowBlocks, plan.rowsPerBlock, plan.slices, plan.slicePackets);
            }
            // Thor's batch normalization on the same rows.
            const Impl::BatchNormKernelPlan plan = Impl::planBatchNormKernels(Impl::DataType::BF16, rows, shape.channels, 0);
            const Impl::Tensor workspace = deviceEmpty(Impl::DataType::UINT8, {std::max<uint64_t>(plan.workspaceBytes, 256)});
            Impl::Tensor runningMean = deviceFloat(shape.channels, 0.0f), runningVariance = deviceFloat(shape.channels, 1.0f);
            Impl::Tensor saveMean = deviceEmpty(Impl::DataType::FP32, {shape.channels});
            Impl::Tensor saveInvStd = deviceEmpty(Impl::DataType::FP32, {shape.channels});
            const double train = timeOnStream(stream, o.runs, o.samples, [&] {
                Impl::launchBatchNormForwardTraining(plan, x, y, scale, bias, runningMean, runningVariance, saveMean, saveInvStd, 0.1, 1.0e-5,
                                                     workspace, stream);
            });
            line("thor BatchNorm fwd_train", train, 2.0 * tensorBytes);
            const double infer = timeOnStream(stream, o.runs, o.samples, [&] {
                Impl::launchBatchNormForwardInference(plan, x, y, scale, bias, runningMean, runningVariance, 1.0e-5, workspace, stream);
            });
            line("thor BatchNorm fwd_infer", infer, 2.0 * tensorBytes);
            const double bwd = timeOnStream(stream, o.runs, o.samples, [&] {
                Impl::launchBatchNormBackward(plan, x, dy, dx, scale, bias, saveMean, saveInvStd, dscale, dbias, workspace, stream);
            });
            line("thor BatchNorm bwd", bwd, 3.0 * tensorBytes);
        } catch (const std::exception& e) {
            std::printf("    failed: %s\n", e.what());
        }
        std::fflush(stdout);
    }
}

}  // namespace othernorms

void runOtherNorms(const Options& o) {
    Stream stream(0);
    othernorms::rmsNorm(o, stream);
    othernorms::adaptiveLayerNorm(o, stream);
    othernorms::instanceNorm(o, stream);
}

std::vector<std::string> splitList(const std::string& text) {
    std::vector<std::string> out;
    std::stringstream all(text);
    std::string one;
    while (std::getline(all, one, ','))
        if (!one.empty())
            out.push_back(one);
    return out;
}

Options parse(int argc, char** argv) {
    Options o;
    bool blocksGiven = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const auto valueOf = [&](const std::string& prefix) -> std::optional<std::string> {
            if (arg.rfind(prefix, 0) == 0)
                return arg.substr(prefix.size());
            return std::nullopt;
        };
        if (auto v = valueOf("--blocks=")) {
            o.blocks = splitList(v.value());
            blocksGiven = true;
        } else if (auto v = valueOf("--batch=")) {
            o.batch = std::stoull(v.value());
        } else if (auto v = valueOf("--size=")) {
            o.size = std::stoull(v.value());
        } else if (auto v = valueOf("--channels=")) {
            for (const std::string& pair : splitList(v.value())) {
                const size_t colon = pair.find(':');
                if (colon == std::string::npos)
                    throw std::invalid_argument("--channels takes block:C[,block:C...], not '" + pair + "'");
                o.channels[pair.substr(0, colon)] = std::stoull(pair.substr(colon + 1));
            }
        } else if (arg == "--census") {
            o.census = true;
        } else if (auto v = valueOf("--census=")) {
            o.census = true;
            o.censusCsv = v.value();
        } else if (arg == "--engines") {
            o.engines = true;
        } else if (arg == "--engines-only") {
            o.engines = true;
            o.enginesOnly = true;
        } else if (auto v = valueOf("--profile=")) {
            o.profile = v.value();
            if (o.profile != "train" && o.profile != "infer")
                throw std::invalid_argument("--profile takes train or infer");
        } else if (arg == "--norms") {
            o.norms = true;
        } else if (arg == "--norms-only") {
            o.norms = true;
            o.normsOnly = true;
        } else if (arg == "--bn-sweep") {
            o.bnSweep = true;
        } else if (arg == "--bn-activation-layers") {
            o.bnActivationLayers = true;
        } else if (arg == "--fp8") {
            o.fp8 = true;
        } else if (arg == "--fold") {
            o.fold = true;
        } else if (arg == "--bias-1x1") {
            o.bias1x1 = true;
        } else if (arg == "--grouped") {
            o.grouped = true;
        } else if (auto v = valueOf("--group-width=")) {
            o.groupWidth = std::stoull(v.value());
        } else if (auto v = valueOf("--placements=")) {
            o.placements = std::max(1, std::stoi(v.value()));
        } else if (arg == "--other-norms") {
            o.otherNorms = true;
        } else if (auto v = valueOf("--batches=")) {
            o.batches = static_cast<uint32_t>(std::stoul(v.value()));
        } else if (auto v = valueOf("--runs=")) {
            o.runs = std::stoi(v.value());
        } else if (auto v = valueOf("--samples=")) {
            o.samples = std::stoi(v.value());
        } else {
            throw std::invalid_argument("unknown argument '" + arg + "'");
        }
    }
    if (o.grouped && !blocksGiven)
        o.blocks = {"resnext50", "regnet"};
    for (const std::string& kind : o.blocks)
        if (!o.channels.count(kind))
            throw std::invalid_argument("unknown block '" + kind + "' (mobilenetv2, convnext, resnet50, resnet50down, resnext50, regnet)");
    if (o.batch == 0 || o.size == 0 || o.batches == 0 || o.runs <= 0 || o.samples <= 0)
        throw std::invalid_argument("--batch, --size, --batches, --runs and --samples must be positive");
    return o;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Options o = parse(argc, argv);
        cudaDeviceProp prop{};
        checkCuda(cudaGetDeviceProperties(&prop, 0), "device properties");
        std::printf("%s; runs %d, samples %d\n", prop.name, o.runs, o.samples);
        if (o.census) {
            runCensus(o);
            return 0;
        }
        if (o.otherNorms) {
            runOtherNorms(o);
            return 0;
        }
        if (o.bias1x1) {
            runBias1x1(o);
            return 0;
        }
        if (o.grouped) {
            runGrouped(o);
            return 0;
        }
        if (!o.enginesOnly && !o.normsOnly)
            for (const std::string& kind : o.blocks) {
                if (o.fold) {
                    if (kind != "convnext")
                        runBlockFold(o, kind);
                    else
                        std::printf("\nblock convnext has no BatchNormalization: nothing folds\n");
                } else if (o.fp8) {
                    runBlockFp8(o, kind);
                } else if (o.profile.empty()) {
                    runBlock(o, kind);
                    if (o.bnActivationLayers && kind != "convnext")
                        runBlock(o, kind, /*bnActivationLayers=*/true);
                } else
                    runProfile(o, kind);
            }
        if (o.engines)
            runEngines(o);
        if (o.norms) {
            runNorms(o);
            runLayerNorms(o);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "thor_conv_block_benchmark: %s\n", e.what());
        return 1;
    }
}

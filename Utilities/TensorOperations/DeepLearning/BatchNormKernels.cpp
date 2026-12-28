#include "Utilities/TensorOperations/DeepLearning/BatchNormKernels.h"

#include "DeepLearning/Implementation/ThorError.h"
#include "Utilities/Common/ScopedGpu.h"
#include "Utilities/Expression/AnnotatedKernels.h"
#include "Utilities/Expression/CudaHelpers.h"
#include "Utilities/Expression/DirectConv1d.h"
#include "Utilities/TensorOperations/DeepLearning/BatchNormKernelsText.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ThorImplementation {
namespace {

// The kernels' blocks and counts (BatchNormKernels.cuh has the same, and says what they are).
constexpr uint32_t kThreads = 256;
constexpr uint32_t kMaxSlicePackets = 32;
constexpr uint32_t kFinishBlocksInFlight = 4;
constexpr uint32_t kSampleSumsChannels = 32;
constexpr uint32_t kSampleSumsThreads = 1024;

// Group normalization's finish kernels' parameter, as BatchNormKernels.cuh has it.
struct GroupFinish {
    uint32_t groupChannels;
    uint32_t groups;
    uint32_t groupsPerBlock;
    uint32_t laneShift;
    uint32_t rowBlocks;
    uint32_t partialStride;
    uint32_t joined;
};

uint32_t elementBytes(DataType dtype) {
    switch (dtype) {
        case DataType::FP16:
        case DataType::BF16:
            return 2;
        case DataType::FP32:
            return 4;
        default:
            return 0;
    }
}

// A launch's blocks: gridDim.x, gridDim.y (a pass over the rows has a sample a row of the grid).
using Grid = std::array<uint32_t, 2>;

uint64_t align16(uint64_t bytes) { return (bytes + 15) / 16 * 16; }

// A grid's rows (CUDA's limit on gridDim.y): samples a plan takes.
constexpr uint64_t kMaxSamples = 65535;
// Rows of a sample a thread takes before its slice of the channels is cut, where the samples overfill the wave
// (planKernels).
constexpr uint64_t kOverfullRowsAThread = 16;

BatchNormPartition partitionOf(const BatchNormKernelPlan& plan) {
    return BatchNormPartition{plan.rows, plan.rowsPerBlock, plan.packets, plan.slicePackets, plan.slices, plan.rowBlocks, plan.applyInOrder ? 1u : 0u};
}

struct Workspace {
    float* partialA;
    float* partialB;
    float* coef;
    float* sampleSums;  // several samples: the backward's sums a sample, [2, samples, channels]
};

uint64_t partialBytesOf(uint64_t samples, uint64_t rowBlocks, uint64_t channels) {
    return align16(samples * rowBlocks * channels * sizeof(float));
}

// The coefficients come first: batchNormApplyCoefficients gives them as a tensor on the workspace's memory.
Workspace carve(const BatchNormKernelPlan& plan, const Tensor& workspace) {
    uint8_t* base = static_cast<uint8_t*>(const_cast<Tensor&>(workspace).getMemPtr());
    const uint64_t coefficientBytes = align16(plan.samples * 6 * plan.channels * sizeof(float));
    const uint64_t partialBytes = partialBytesOf(plan.samples, plan.rowBlocks, plan.channels);
    Workspace w;
    w.coef = reinterpret_cast<float*>(base);
    w.partialA = reinterpret_cast<float*>(base + coefficientBytes);
    w.partialB = reinterpret_cast<float*>(base + coefficientBytes + partialBytes);
    w.sampleSums = reinterpret_cast<float*>(base + coefficientBytes + 2 * partialBytes);
    return w;
}

void requirePlan(const BatchNormKernelPlan& plan) {
    if (plan.packets == 0 || plan.slicePackets == 0 || plan.slices == 0 || plan.rowBlocks == 0 || plan.rowsPerBlock == 0 ||
        plan.statsBlocks != plan.rowBlocks * plan.slices || plan.vec * plan.packets != plan.channels || plan.samples == 0 ||
        plan.samples > kMaxSamples || plan.groupChannels == 0 || plan.channels % plan.groupChannels != 0 || plan.kernels == nullptr)
        throw std::invalid_argument("Thor batch normalization: the plan is not one planBatchNormKernels made.");
}

void requireFp32Channels(const Tensor& t, uint64_t channels, const Tensor& x, const char* name) {
    if (!t.isInitialized() || t.getDataType() != DataType::FP32 || t.getTotalNumElements() < channels ||
        t.getPlacement() != x.getPlacement()) {
        throw std::invalid_argument(std::string("Thor batch normalization: ") + name +
                                    " must be an FP32 tensor of at least `channels` values on x's GPU.");
    }
}

void requireRows(const Tensor& t, const BatchNormKernelPlan& plan, const Tensor& x, const char* name) {
    const uint64_t alignment = plan.form == BatchNormKernelForm::Packets ? 16 : elementBytes(plan.dtype);
    if (!t.isInitialized() || t.getDataType() != plan.dtype || t.getTotalNumElements() < plan.samples * plan.rows * plan.channels ||
        t.getPlacement() != x.getPlacement() || !t.isAligned(alignment)) {
        throw std::invalid_argument(std::string("Thor batch normalization: ") + name + " must be a " +
                                    TensorDescriptor::getElementTypeName(plan.dtype) + " tensor of [samples * rows, channels] on x's GPU" +
                                    (plan.form == BatchNormKernelForm::Packets ? ", 16-byte aligned (the plan's packet form)." : "."));
    }
}

void requireWorkspace(const BatchNormKernelPlan& plan, const Tensor& workspace, const Tensor& x) {
    requirePlan(plan);
    if (!workspace.isInitialized() || workspace.getArraySizeInBytes() < plan.workspaceBytes || !workspace.isAligned(16) ||
        workspace.getPlacement() != x.getPlacement()) {
        throw std::invalid_argument("Thor batch normalization: the workspace is smaller than the plan's, misaligned or elsewhere.");
    }
}

// The finish kernels' form for a plan: a thread a channel of a sample where one round of its loads takes every row
// block, a warp otherwise (see kFinishBlocksInFlight).
bool finishByThread(const BatchNormKernelPlan& plan) { return plan.rowBlocks <= kFinishBlocksInFlight; }

// Their blocks: `items` channels (of every sample), a warp or a thread each.
uint32_t finishBlocks(uint64_t items, bool byThread) {
    const uint64_t perBlock = byThread ? kThreads : kThreads / 32;
    return static_cast<uint32_t>((items + perBlock - 1) / perBlock);
}

Grid passGrid(const BatchNormKernelPlan& plan) { return {plan.statsBlocks, plan.samples}; }

// Group normalization's finishes (BatchNormKernels.cuh's comment). Joining a channel's row blocks themselves: lanes for them,
// one round of their loads where 32 lanes or fewer do it. After the channels' own launch (joined): a lane a channel.
// As many whole groups a block as its slots take, at least one.
GroupFinish groupFinishOf(const BatchNormKernelPlan& plan, bool joined) {
    GroupFinish layout;
    layout.groupChannels = plan.groupChannels;
    layout.groups = static_cast<uint32_t>(plan.channels / plan.groupChannels);
    layout.rowBlocks = plan.rowBlocks;
    layout.partialStride = plan.rowBlocks;
    layout.joined = joined ? 1u : 0u;
    layout.laneShift = 0;
    while (!joined && layout.laneShift < 5 && (kFinishBlocksInFlight << layout.laneShift) < plan.rowBlocks)
        ++layout.laneShift;
    const uint32_t slots = kThreads >> layout.laneShift;
    layout.groupsPerBlock = std::min(layout.groups, std::max<uint32_t>(1, slots / layout.groupChannels));
    return layout;
}

// Whether a plan's group finishes are two launches (BatchNormKernels.cuh, GroupFinish): where a block joining its group's
// channels' row blocks itself would take kGroupFinishStagesFromRounds rounds or more with 8 lanes or more a slot (two
// or more rounds of a lane's loads and three or more shuffles of each sum a round), and from
// kGroupFinishStagesFromShortRounds with fewer. From the 2429 variants run with its FP64 sums' serial cost taken off
// (43 ns a slot the first slot of a group added): at 16 lanes and 4 rounds two launches were 1.3 us faster, at 4 lanes
// and 4 rounds the same, at 2 lanes and 3 rounds 1.5 us slower. A lane a channel (at most kFinishBlocksInFlight row
// blocks) has nothing for a first launch to save, and the channels' launch needs two row blocks to write to.
constexpr uint32_t kGroupFinishStagesFromRounds = 3;
constexpr uint32_t kGroupFinishStagesFromShortRounds = 5;

bool groupFinishInStages(const BatchNormKernelPlan& plan) {
    if (plan.rowBlocks < 2)
        return false;
    if (plan.groupFinishStages != 0)
        return plan.groupFinishStages == 2;
    const GroupFinish whole = groupFinishOf(plan, false);
    const uint32_t slots = kThreads >> whole.laneShift;
    const uint32_t rounds = (whole.groupsPerBlock * whole.groupChannels + slots - 1) / slots;
    return whole.laneShift > 0 && rounds >= (whole.laneShift >= 3 ? kGroupFinishStagesFromRounds : kGroupFinishStagesFromShortRounds);
}

Grid groupFinishGrid(const BatchNormKernelPlan& plan, const GroupFinish& layout) {
    return {(layout.groups + layout.groupsPerBlock - 1) / layout.groupsPerBlock, plan.samples};
}

// The launches with running statistics are batch normalization's: one sample, a channel's own statistics.
void requireOneSample(const BatchNormKernelPlan& plan, const char* what) {
    if (plan.samples != 1)
        throw std::invalid_argument(std::string("Thor batch normalization: ") + what +
                                    " is batch normalization's (one sample); this plan normalizes each of " +
                                    std::to_string(plan.samples) + " samples on its own.");
    if (plan.groupChannels != 1)
        throw std::invalid_argument(std::string("Thor batch normalization: ") + what +
                                    " is batch normalization's (a channel's own statistics); this plan normalizes groups of " +
                                    std::to_string(plan.groupChannels) + " channels.");
}

// Queues a kernel in blocks of the threads it was compiled for. The arguments are its parameters' values, each of its
// parameter's type.
template <typename... Arguments>
void launch(const DirectConv1dKernel& kernel, Grid grid, const Stream& stream, const Arguments&... arguments) {
    std::array<const void*, sizeof...(Arguments)> values = {&arguments...};
    CU_CHECK(cuLaunchKernel(kernel.function, grid[0], grid[1], 1, kernel.threads_per_block, 1, 1, 0, stream.getStream(), const_cast<void**>(values.data()), nullptr));
}

const float* floats(const Tensor& tensor) { return tensor.getMemPtr<float>(); }
float* floats(Tensor& tensor) { return tensor.getMemPtr<float>(); }
const void* rowsOf(const Tensor& tensor) { return tensor.getMemPtr(); }
void* rowsOf(Tensor& tensor) { return tensor.getMemPtr(); }

void requireStream(const Tensor& x, Stream& stream) { THOR_THROW_IF_FALSE(stream.getGpuNum() == x.getPlacement().getDeviceNum()); }

}  // namespace

// The kernels of a plan's type and form, each compiled the first time it is asked for (prepareBatchNormKernels asks for
// those a layer's launches take). Equal ones are one compile in the process while one of them exists, so plans of one type
// and form share theirs.
class BatchNormKernels {
   public:
    BatchNormKernels(DataType dtype, uint32_t vec, int gpuNum) : dtype_(dtype), vec_(vec), gpuNum_(gpuNum) {}

    // The passes over the rows, the last three with no activation (BatchNormEpilogueKernels has those with one).
    [[nodiscard]] const DirectConv1dKernel& statistics() const { return pass(statistics_, "batchNormStatsKernel", {}, 3); }
    [[nodiscard]] const DirectConv1dKernel& apply() const { return pass(apply_, "batchNormApplyKernel", {"IdentityEpilogue"}, 3); }
    [[nodiscard]] const DirectConv1dKernel& backwardSums() const { return pass(backwardSums_, "batchNormBackwardSumsKernel", {"IdentityEpilogue"}, 8); }
    [[nodiscard]] const DirectConv1dKernel& backwardApply() const { return pass(backwardApply_, "batchNormBackwardApplyKernel", {"IdentityEpilogue"}, 4); }
    // byThread: a thread a channel (LANES = 1), else a warp (32).
    [[nodiscard]] const DirectConv1dKernel& forwardFinish(bool byThread) const {
        return compiled(forwardFinish_[byThread], "batchNormForwardFinishKernel", {byThread ? "1" : "32"}, DataType::FP32, 9);
    }
    [[nodiscard]] const DirectConv1dKernel& backwardFinish(bool byThread) const {
        return compiled(backwardFinish_[byThread], "batchNormBackwardFinishKernel", {byThread ? "1" : "32"}, DataType::FP32, 10);
    }
    [[nodiscard]] const DirectConv1dKernel& inferenceCoefficients() const { return channels(inferenceCoefficients_, "batchNormInferenceCoefficientsKernel", 5); }
    [[nodiscard]] const DirectConv1dKernel& runningBackwardCoefficients() const {
        return channels(runningBackwardCoefficients_, "batchNormRunningBackwardCoefficientsKernel", 5);
    }
    [[nodiscard]] const DirectConv1dKernel& sampleGradientSums() const {
        return channels(sampleGradientSums_, "batchNormSampleGradientSumsKernel", 3, kSampleSumsThreads);
    }
    [[nodiscard]] const DirectConv1dKernel& groupChannelMoments() const { return channels(groupChannelMoments_, "groupNormChannelMomentsKernel", 2); }
    [[nodiscard]] const DirectConv1dKernel& groupChannelSums() const { return channels(groupChannelSums_, "groupNormChannelSumsKernel", 2); }
    [[nodiscard]] const DirectConv1dKernel& groupForwardFinish() const { return channels(groupForwardFinish_, "groupNormForwardFinishKernel", 7); }
    [[nodiscard]] const DirectConv1dKernel& groupBackwardFinish() const { return channels(groupBackwardFinish_, "groupNormBackwardFinishKernel", 10); }

   private:
    struct Slot {
        std::once_flag once;
        DirectConv1dKernel kernel;
    };
    const DirectConv1dKernel& compiled(Slot& slot, const char* name, const std::vector<std::string>& arguments, DataType values, uint32_t tensors,
                                       uint32_t threads = kThreads) const {
        std::call_once(slot.once, [&]() {
            ScopedGpu scopedGpu(gpuNum_);
            const std::string label = std::string("thor_") + name;
            slot.kernel = compileDirectKernel(standaloneSource(annotatedKernel(thor::batchnorm::kHeaderSource, name, arguments), label, {values}), label, tensors,
                                              gpuNum_, threads);
        });
        return slot.kernel;
    }
    // A pass over the rows: a template on their type and packet width, then `more`.
    const DirectConv1dKernel& pass(Slot& slot, const char* name, const std::vector<std::string>& more, uint32_t tensors) const {
        std::vector<std::string> arguments = {batchNormElementType(dtype_), std::to_string(vec_)};
        arguments.insert(arguments.end(), more.begin(), more.end());
        return compiled(slot, name, arguments, dtype_, tensors);
    }
    // A kernel over the channels, of FP32 values and no template.
    const DirectConv1dKernel& channels(Slot& slot, const char* name, uint32_t tensors, uint32_t threads = kThreads) const {
        return compiled(slot, name, {}, DataType::FP32, tensors, threads);
    }

    const DataType dtype_;
    const uint32_t vec_;
    const int gpuNum_;
    mutable Slot statistics_, apply_, backwardSums_, backwardApply_, forwardFinish_[2], backwardFinish_[2], inferenceCoefficients_, runningBackwardCoefficients_,
        sampleGradientSums_, groupChannelMoments_, groupChannelSums_, groupForwardFinish_, groupBackwardFinish_;
};

const char* batchNormElementType(DataType dtype) {
    switch (dtype) {
        case DataType::FP32:
            return "float";
        case DataType::FP16:
            return "__half";
        case DataType::BF16:
            return "__nv_bfloat16";
        default:
            throw std::invalid_argument("Thor batch normalization takes FP16, BF16 or FP32 rows.");
    }
}

void prepareBatchNormKernels(const BatchNormKernelPlan& plan, const BatchNormKernelUse& use) {
    requirePlan(plan);
    const BatchNormKernels& kernels = *plan.kernels;
    const bool grouped = plan.groupChannels > 1;
    const bool inStages = grouped && groupFinishInStages(plan);
    if (use.statistics) {
        (void)kernels.statistics();
        if (inStages) (void)kernels.groupChannelMoments();
        (void)(grouped ? kernels.groupForwardFinish() : kernels.forwardFinish(finishByThread(plan)));
    }
    if (use.runningStatistics) (void)kernels.inferenceCoefficients();
    if (!use.epilogue) (void)kernels.apply();
    if (!use.backward) return;
    if (use.statistics) {
        if (!use.epilogue) (void)kernels.backwardSums();
        if (inStages) (void)kernels.groupChannelSums();
        (void)(grouped ? kernels.groupBackwardFinish() : kernels.backwardFinish(finishByThread(plan)));
        if (plan.samples > 1) (void)kernels.sampleGradientSums();
        if (!use.epilogue) (void)kernels.backwardApply();
    }
    // Without an epilogue that backward is BatchNormalizationInferenceBackward's, but for a fused one.
    if (use.runningStatistics && (use.epilogue || use.backwardMayFuse)) (void)kernels.runningBackwardCoefficients();
}

namespace {

// The statistics pass and the forward finish. running: batch normalization's running statistics (one sample), or none.
void launchStatisticsAndFinish(const BatchNormKernelPlan& plan,
                               const Tensor& x,
                               const Tensor& gamma,
                               const Tensor& beta,
                               float* runningMean,
                               float* runningVariance,
                               Tensor& saveMean,
                               Tensor& saveInvStd,
                               double exponentialAverageFactor,
                               double epsilon,
                               const Tensor& workspace,
                               Stream& stream,
                               bool summed) {
    requireWorkspace(plan, workspace, x);
    requireRows(x, plan, x, "x");
    requireFp32Channels(gamma, plan.channels, x, "gamma");
    requireFp32Channels(beta, plan.channels, x, "beta");
    requireFp32Channels(saveMean, plan.samples * plan.channels, x, "saved mean");
    requireFp32Channels(saveInvStd, plan.samples * plan.channels, x, "saved inverse standard deviation");
    THOR_THROW_IF_FALSE(epsilon > 0.0);
    requireStream(x, stream);
    const Workspace w = carve(plan, workspace);
    const BatchNormPartition part = partitionOf(plan);
    ScopedGpu scopedGpu(plan.gpuNum);
    const BatchNormKernels& kernels = *plan.kernels;
    if (!summed) launch(kernels.statistics(), passGrid(plan), stream, rowsOf(x), w.partialA, w.partialB, part);
    if (plan.groupChannels > 1) {
        THOR_THROW_IF_FALSE(runningMean == nullptr && runningVariance == nullptr);
        const uint32_t channels = static_cast<uint32_t>(plan.channels);
        const bool inStages = groupFinishInStages(plan);
        if (inStages) {
            launch(kernels.groupChannelMoments(), {finishBlocks(plan.samples * plan.channels, false), 1}, stream, w.partialA, w.partialB, plan.rows,
                   plan.rowsPerBlock, plan.rowBlocks, channels, plan.samples);
        }
        const GroupFinish layout = groupFinishOf(plan, inStages);
        launch(kernels.groupForwardFinish(), groupFinishGrid(plan, layout), stream, w.partialA, w.partialB, floats(gamma), floats(beta), floats(saveMean),
               floats(saveInvStd), w.coef, plan.rows, plan.rowsPerBlock, channels, layout, static_cast<float>(epsilon));
        return;
    }
    const bool byThread = finishByThread(plan);
    launch(kernels.forwardFinish(byThread), {finishBlocks(plan.samples * plan.channels, byThread), 1}, stream, w.partialA, w.partialB, floats(gamma),
           floats(beta), runningMean, runningVariance, floats(saveMean), floats(saveInvStd), w.coef, plan.rows, plan.rowsPerBlock, plan.rowBlocks,
           static_cast<uint32_t>(plan.channels), plan.samples, static_cast<float>(exponentialAverageFactor), static_cast<float>(epsilon));
}

}  // namespace

bool batchNormKernelsCover(DataType dataType, uint64_t channels) {
    return elementBytes(dataType) != 0 && channels != 0 && channels <= kBatchNormMaxChannels;
}

namespace {

BatchNormKernelPlan planKernels(DataType dtype, uint64_t samples, uint64_t rows, uint64_t channels, uint64_t groupChannels, int gpuNum,
                                bool packetsAllowed, const BatchNormKernelTuning& tuning) {
    if (!batchNormKernelsCover(dtype, channels))
        throw std::invalid_argument("Thor batch normalization takes FP16, BF16 or FP32 rows of 1 to 2^24 channels.");
    if (groupChannels == 0 || channels % groupChannels != 0)
        throw std::invalid_argument("Thor group normalization: the groups must divide the channels.");
    if (samples == 0 || samples > kMaxSamples)
        throw std::invalid_argument("Thor batch normalization: 1 to 65535 samples.");
    if (rows == 0 || rows > (uint64_t{1} << 48) / channels / samples)
        throw std::invalid_argument("Thor batch normalization: rows out of range (samples * rows * channels at most 2^48).");
    const uint32_t bytes = elementBytes(dtype);
    BatchNormKernelPlan plan;
    plan.dtype = dtype;
    plan.samples = static_cast<uint32_t>(samples);
    plan.rows = rows;
    plan.channels = channels;
    plan.groupChannels = static_cast<uint32_t>(groupChannels);
    if (tuning.groupFinishStages > 2)
        throw std::invalid_argument("Thor group normalization: the finishes are one launch or two.");
    plan.groupFinishStages = tuning.groupFinishStages;
    plan.gpuNum = gpuNum;
    plan.form = packetsAllowed && (channels * bytes) % 16 == 0 ? BatchNormKernelForm::Packets : BatchNormKernelForm::Elements;
    plan.vec = plan.form == BatchNormKernelForm::Packets ? 16 / bytes : 1;
    plan.packets = static_cast<uint32_t>(channels / plan.vec);
    // Slices of at most 32 packets (or the tuning's; wider for many samples of few rows, below), as even as they can
    // be: a slice takes 256 / slicePackets rows a step.
    if (tuning.slicePackets > kMaxSlicePackets)
        throw std::invalid_argument("Thor batch normalization: a slice is at most 32 packets.");
    ScopedGpu scopedGpu(gpuNum);
    int multiprocessors = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, gpuNum));
    // A small tensor (the packet form with fewer than 12 packets a thread at one block an SM) runs one block an SM, and
    // one slice of 16 to 32 packets is cut in two: half the row blocks, so half the partials the statistics store and
    // the finish reads (measured: Log 194's sweep; the element form was not swept and keeps the general rule).
    const bool small = plan.form == BatchNormKernelForm::Packets &&
                       samples * rows * plan.packets < uint64_t{12} * kThreads * static_cast<uint64_t>(multiprocessors);
    const uint64_t blocksPerMultiprocessor = tuning.blocksPerMultiprocessor != 0 ? tuning.blocksPerMultiprocessor : (small ? 1 : 2);
    const uint64_t waveBlocks = static_cast<uint64_t>(multiprocessors) * blocksPerMultiprocessor;
    uint32_t widest = kMaxSlicePackets;
    if (tuning.slicePackets != 0) {
        widest = tuning.slicePackets;
    } else if (samples > 1 && samples >= waveBlocks) {
        // As many samples as the wave has blocks (each sample's own block fills it): wider slices, a thread taking up to
        // kOverfullRowsAThread of a sample's rows before the slice is cut (a power of two of packets, to all a block's
        // threads). The blocks wait for the wave anyway, so fewer of them, each with more rows a thread, cost less:
        // every thread loads its channels' coefficients, and at 30 rows a sample and 8 lanes a column those loads
        // were as many bytes as the rows themselves. The 2417 sweep, 512 samples at 32 MB: 30 rows of 1024 BF16
        // channels (2048 blocks a pass, 4 rows a thread) took 83 us backward and 61 rows of 512 (1024 blocks) 53,
        // against 35 to 38 where a sample is one block (512) and 29 to 31 in one wave.
        // Fewer samples keep slices of 32 even where those are more blocks than the wave (2419 to 2425 widened them
        // too): wide slices then leave the wave part empty with long runs of rows a thread, and at 16 MB, inside the
        // cache, 128 samples were 13 to 33% slower forward and 2 to 18% backward for it (FP32 128 x 30 x 1024: 17.3
        // against 13.0 us and 21.9 against 18.6; BF16 128 x 61 x 1024: 18.0 / 15.0 and 22.6 / 20.7), while 512 samples
        // were within 7% either way there and 12 to 26% faster backward at 32 MB (the 2425 variants run).
        widest = kMaxSlicePackets;
        while (widest < kThreads && static_cast<uint64_t>(kThreads / widest) * kOverfullRowsAThread > rows)
            widest *= 2;
    } else if (small && plan.packets >= 16 && plan.packets <= kMaxSlicePackets) {
        widest = (plan.packets + 1) / 2;
    }
    plan.slices = (plan.packets + widest - 1) / widest;
    plan.slicePackets = (plan.packets + plan.slices - 1) / plan.slices;
    plan.applyInOrder = tuning.applyInOrder;
    const uint64_t rowsPerStep = kThreads / plan.slicePackets;
    // Two blocks an SM in all (one wave; one for a small tensor; or the tuning's), or as many row blocks as there are
    // steps of rows. The samples and slices share the wave: each takes its part of the blocks, rounded down so that all
    // of them fit (rounding up left a tail past the wave: InstanceNorm's backward 39 against BatchNorm's 31 us on the
    // same bytes at 352 blocks of 340, 326 against 296 at 384; Log 200).
    const uint64_t wanted = std::max<uint64_t>(1, waveBlocks / (plan.slices * samples));
    const uint64_t rowBlocks = std::min<uint64_t>((rows + rowsPerStep - 1) / rowsPerStep, wanted);
    plan.rowsPerBlock = (rows + rowBlocks - 1) / rowBlocks;
    plan.rowBlocks = static_cast<uint32_t>((rows + plan.rowsPerBlock - 1) / plan.rowsPerBlock);
    plan.statsBlocks = plan.rowBlocks * plan.slices;
    plan.workspaceBytes = 2 * partialBytesOf(samples, plan.rowBlocks, channels) + align16(samples * 6 * channels * sizeof(float)) +
                          (samples > 1 ? align16(2 * samples * channels * sizeof(float)) : 0);
    plan.kernels = std::make_shared<const BatchNormKernels>(dtype, plan.vec, gpuNum);
    return plan;
}

}  // namespace

BatchNormKernelPlan planBatchNormKernels(DataType dtype, uint64_t rows, uint64_t channels, int gpuNum, bool packetsAllowed,
                                         const BatchNormKernelTuning& tuning) {
    return planKernels(dtype, 1, rows, channels, 1, gpuNum, packetsAllowed, tuning);
}

BatchNormKernelPlan planInstanceNormKernels(DataType dtype, uint64_t samples, uint64_t rowsPerSample, uint64_t channels, int gpuNum,
                                            bool packetsAllowed, const BatchNormKernelTuning& tuning) {
    return planKernels(dtype, samples, rowsPerSample, channels, 1, gpuNum, packetsAllowed, tuning);
}

BatchNormKernelPlan planGroupNormKernels(DataType dtype, uint64_t samples, uint64_t rowsPerSample, uint64_t channels, uint64_t groups,
                                         int gpuNum, bool packetsAllowed, const BatchNormKernelTuning& tuning) {
    if (groups == 0 || groups > channels || channels % groups != 0)
        throw std::invalid_argument("Thor group normalization: 1 to `channels` groups that divide the channels.");
    return planKernels(dtype, samples, rowsPerSample, channels, channels / groups, gpuNum, packetsAllowed, tuning);
}

BatchNormPartition batchNormPartition(const BatchNormKernelPlan& plan) {
    requirePlan(plan);
    return partitionOf(plan);
}

BatchNormWorkspaceView batchNormWorkspaceView(const BatchNormKernelPlan& plan, const Tensor& workspace, const Tensor& x) {
    requireWorkspace(plan, workspace, x);
    const Workspace w = carve(plan, workspace);
    return BatchNormWorkspaceView{w.partialA, w.partialB, w.coef};
}

void requireBatchNormRows(const BatchNormKernelPlan& plan, const Tensor& tensor, const Tensor& x, const char* name) {
    requireRows(tensor, plan, x, name);
}

void launchBatchNormStatistics(const BatchNormKernelPlan& plan,
                               const Tensor& x,
                               const Tensor& gamma,
                               const Tensor& beta,
                               Tensor& runningMean,
                               Tensor& runningVariance,
                               Tensor& saveMean,
                               Tensor& saveInvStd,
                               double exponentialAverageFactor,
                               double epsilon,
                               const Tensor& workspace,
                               Stream stream,
                               bool summed) {
    requireOneSample(plan, "a training forward with running statistics");
    requireFp32Channels(runningMean, plan.channels, x, "running mean");
    requireFp32Channels(runningVariance, plan.channels, x, "running variance");
    launchStatisticsAndFinish(plan, x, gamma, beta, runningMean.getMemPtr<float>(), runningVariance.getMemPtr<float>(), saveMean, saveInvStd,
                              exponentialAverageFactor, epsilon, workspace, stream, summed);
}

void launchBatchNormSampleStatistics(const BatchNormKernelPlan& plan,
                                     const Tensor& x,
                                     const Tensor& gamma,
                                     const Tensor& beta,
                                     Tensor& saveMean,
                                     Tensor& saveInvStd,
                                     double epsilon,
                                     const Tensor& workspace,
                                     Stream stream,
                                     bool summed) {
    launchStatisticsAndFinish(plan, x, gamma, beta, nullptr, nullptr, saveMean, saveInvStd, 0.0, epsilon, workspace, stream, summed);
}

void launchBatchNormInferenceCoefficients(const BatchNormKernelPlan& plan,
                                          const Tensor& x,
                                          const Tensor& gamma,
                                          const Tensor& beta,
                                          const Tensor& runningMean,
                                          const Tensor& runningVariance,
                                          double epsilon,
                                          const Tensor& workspace,
                                          Stream stream) {
    requireWorkspace(plan, workspace, x);
    requireOneSample(plan, "the forward on the running statistics");
    for (const auto& [tensor, name] : {std::pair<const Tensor*, const char*>{&gamma, "gamma"},
                                       {&beta, "beta"},
                                       {&runningMean, "running mean"},
                                       {&runningVariance, "running variance"}})
        requireFp32Channels(*tensor, plan.channels, x, name);
    THOR_THROW_IF_FALSE(epsilon > 0.0);
    requireStream(x, stream);
    const Workspace w = carve(plan, workspace);
    const uint32_t channels = static_cast<uint32_t>(plan.channels);
    ScopedGpu scopedGpu(plan.gpuNum);
    launch(plan.kernels->inferenceCoefficients(), {(channels + kThreads - 1) / kThreads, 1}, stream, floats(gamma), floats(beta), floats(runningMean),
           floats(runningVariance), w.coef, channels, static_cast<float>(epsilon));
}

void launchBatchNormRunningBackwardCoefficients(const BatchNormKernelPlan& plan,
                                                const Tensor& x,
                                                const Tensor& gamma,
                                                const Tensor& beta,
                                                const Tensor& runningMean,
                                                const Tensor& runningVariance,
                                                double epsilon,
                                                const Tensor& workspace,
                                                Stream stream) {
    requireWorkspace(plan, workspace, x);
    requireOneSample(plan, "the backward on the running statistics");
    for (const auto& [tensor, name] : {std::pair<const Tensor*, const char*>{&gamma, "gamma"},
                                       {&beta, "beta"},
                                       {&runningMean, "running mean"},
                                       {&runningVariance, "running variance"}})
        requireFp32Channels(*tensor, plan.channels, x, name);
    THOR_THROW_IF_FALSE(epsilon > 0.0);
    requireStream(x, stream);
    const Workspace w = carve(plan, workspace);
    const uint32_t channels = static_cast<uint32_t>(plan.channels);
    ScopedGpu scopedGpu(plan.gpuNum);
    launch(plan.kernels->runningBackwardCoefficients(), {(channels + kThreads - 1) / kThreads, 1}, stream, floats(gamma), floats(beta), floats(runningMean),
           floats(runningVariance), w.coef, channels, static_cast<float>(epsilon));
}

Tensor batchNormApplyCoefficients(const BatchNormKernelPlan& plan, const Tensor& workspace, bool backward) {
    requireWorkspace(plan, workspace, workspace);
    return Tensor::startOfAllocation(workspace, TensorDescriptor(DataType::FP32, {static_cast<uint64_t>(plan.samples) * (backward ? 6 : 3) * plan.channels}));
}

BatchNormPartials batchNormPartials(const BatchNormKernelPlan& plan, const Tensor& workspace) {
    requireWorkspace(plan, workspace, workspace);
    const Workspace w = carve(plan, workspace);
    const auto on = [&](float* address) {
        return Tensor::onBorrowedMemory(workspace.getPlacement(), TensorDescriptor(DataType::FP32, {plan.samples * plan.channels, plan.rowBlocks}), address, std::make_shared<Tensor>(workspace));
    };
    return {on(w.partialA), on(w.partialB)};
}

namespace {

// One of the passes over the rows, with no ports yet. arguments: what its template takes after the type and the packet.
FusableKernel fusablePass(const BatchNormKernelPlan& plan, const char* name, const char* label, const std::vector<std::string>& arguments, const std::string& epilogue) {
    requirePlan(plan);
    FusableKernel fusable;
    KernelStitcher::KernelSource& source = fusable.source;
    std::vector<std::string> all = {batchNormElementType(plan.dtype), std::to_string(plan.vec)};
    all.insert(all.end(), arguments.begin(), arguments.end());
    source = annotatedKernel(thor::batchnorm::kHeaderSource, name, all);
    source.prelude = epilogue + source.prelude;
    source.label = std::string(plan.groupChannels > 1 ? "group_norm_" : plan.samples > 1 ? "instance_norm_" : "batch_norm_") + label;
    source.channels = plan.channels;
    source.block_threads = kThreads;
    source.elements_per_slot = plan.vec;
    source.sensitive = true;  // four rows of packets and the channels' coefficients are in its registers
    for (const KernelStitcher::KernelParameter& member : source.parameters.back().members) source.scalars.push_back({member.type, member.name});
    fusable.launch = [grid = passGrid(plan), part = partitionOf(plan)](const DirectConv1dKernel&) {
        // The plan's own grid, whatever the fused kernel's registers.
        FusableLaunch launch;
        launch.blocks = grid[0];
        launch.lines = grid[1];
        launch.scalars = {part.rows, part.rowsPerBlock, part.packets, part.slicePackets, part.slices, part.rowBlocks, part.applyInOrder};
        return launch;
    };
    return fusable;
}

// One that takes the epilogue.
FusableKernel fusableApplyKernel(const BatchNormKernelPlan& plan, const char* name, const char* label, const std::string& epilogue) {
    return fusablePass(plan, name, label, {epilogue.empty() ? "IdentityEpilogue" : "Epilogue"}, epilogue);
}

using KernelStitcher::PortAccess;

uint32_t portAlignment(const BatchNormKernelPlan& plan) { return plan.vec > 1 ? 16 : 0; }
KernelStitcher::KernelPort rowsPort(const BatchNormKernelPlan& plan, const char* name, const std::string& tensor, PortAccess access) {
    return {name, tensor, plan.dtype, access, plan.samples * plan.rows * plan.channels, portAlignment(plan)};
}
KernelStitcher::KernelPort coefficientsPort(const BatchNormKernelPlan& plan, const std::string& tensor, uint64_t of_a_channel) {
    return {"coef", tensor, DataType::FP32, PortAccess::Other, plan.samples * of_a_channel * plan.channels, portAlignment(plan)};
}

// A value a channel of every sample.
KernelStitcher::KernelPort channelsPort(const BatchNormKernelPlan& plan, const char* name, const std::string& tensor, uint64_t samples) {
    return {name, tensor, DataType::FP32, PortAccess::Other, samples * plan.channels};
}
KernelStitcher::KernelPort partialsPort(const BatchNormKernelPlan& plan, const char* name, const std::string& tensor) {
    return {name, tensor, DataType::FP32, PortAccess::Other, plan.samples * plan.channels * plan.rowBlocks};
}

}  // namespace

FusableKernel fusableBatchNormStatistics(const BatchNormKernelPlan& plan, const BatchNormStatisticsFusion& sums) {
    FusableKernel fusable = fusablePass(plan, "batchNormStatsKernel", "statistics", {}, {});
    fusable.source.inputs = {rowsPort(plan, "x", sums.x, PortAccess::Elementwise)};
    fusable.source.outputs = {partialsPort(plan, "partialMean", sums.partial_mean), partialsPort(plan, "partialM2", sums.partial_m2)};
    return fusable;
}

FusableKernel fusableBatchNormBackwardSums(const BatchNormKernelPlan& plan, const BatchNormBackwardSumsFusion& sums, const std::string& epilogue) {
    FusableKernel fusable = fusableApplyKernel(plan, "batchNormBackwardSumsKernel", "backward_sums", epilogue);
    fusable.source.inputs = {rowsPort(plan, "x", sums.x, PortAccess::Other), rowsPort(plan, "dy", sums.dy, PortAccess::Elementwise),
                             channelsPort(plan, "gamma", sums.gamma, 1), channelsPort(plan, "beta", sums.beta, 1),
                             channelsPort(plan, "saveMean", sums.mean, plan.samples), channelsPort(plan, "saveInvStd", sums.inv_std, plan.samples)};
    fusable.source.outputs = {partialsPort(plan, "partialG", sums.partial_g), partialsPort(plan, "partialGX", sums.partial_gx)};
    return fusable;
}

FusableKernel fusableBatchNormApply(const BatchNormKernelPlan& plan, const BatchNormApplyFusion& apply, const std::string& epilogue) {
    FusableKernel fusable = fusableApplyKernel(plan, "batchNormApplyKernel", "apply", epilogue);
    fusable.source.inputs = {rowsPort(plan, "x", apply.x, PortAccess::Elementwise), coefficientsPort(plan, apply.coefficients, 3)};
    fusable.source.outputs = {rowsPort(plan, "y", apply.y, PortAccess::Elementwise)};
    return fusable;
}

FusableKernel fusableBatchNormBackwardApply(const BatchNormKernelPlan& plan, const BatchNormBackwardApplyFusion& apply, const std::string& epilogue) {
    FusableKernel fusable = fusableApplyKernel(plan, "batchNormBackwardApplyKernel", "backward_apply", epilogue);
    fusable.source.inputs = {rowsPort(plan, "x", apply.x, PortAccess::Other), rowsPort(plan, "dy", apply.dy, PortAccess::Other),
                             coefficientsPort(plan, apply.coefficients, 6)};
    fusable.source.outputs = {rowsPort(plan, "dx", apply.dx, PortAccess::Elementwise)};
    return fusable;
}

void launchBatchNormApply(const BatchNormKernelPlan& plan, const Tensor& x, Tensor& y, const Tensor& workspace, Stream stream) {
    requireWorkspace(plan, workspace, x);
    requireRows(x, plan, x, "x");
    requireRows(y, plan, x, "y");
    requireStream(x, stream);
    const Workspace w = carve(plan, workspace);
    const BatchNormPartition part = partitionOf(plan);
    ScopedGpu scopedGpu(plan.gpuNum);
    launch(plan.kernels->apply(), passGrid(plan), stream, rowsOf(x), rowsOf(y), w.coef, part);
}

void launchBatchNormBackwardFinish(const BatchNormKernelPlan& plan,
                                   const Tensor& x,
                                   const Tensor& gamma,
                                   const Tensor& beta,
                                   const Tensor& saveMean,
                                   const Tensor& saveInvStd,
                                   Tensor& dGamma,
                                   Tensor& dBeta,
                                   const Tensor& workspace,
                                   Stream stream) {
    requireWorkspace(plan, workspace, x);
    for (const auto& [tensor, name] : {std::pair<const Tensor*, const char*>{&gamma, "gamma"},
                                       {&beta, "beta"},
                                       {&dGamma, "dgamma"},
                                       {&dBeta, "dbeta"}})
        requireFp32Channels(*tensor, plan.channels, x, name);
    requireFp32Channels(saveMean, plan.samples * plan.channels, x, "saved mean");
    requireFp32Channels(saveInvStd, plan.samples * plan.channels, x, "saved inverse standard deviation");
    requireStream(x, stream);
    const Workspace w = carve(plan, workspace);
    ScopedGpu scopedGpu(plan.gpuNum);
    const uint32_t channels = static_cast<uint32_t>(plan.channels);
    const BatchNormKernels& kernels = *plan.kernels;
    const float invRows = 1.0f / static_cast<float>(plan.rows);
    if (plan.groupChannels > 1) {
        const bool inStages = groupFinishInStages(plan);
        if (inStages)
            launch(kernels.groupChannelSums(), {finishBlocks(plan.samples * plan.channels, false), 1}, stream, w.partialA, w.partialB, plan.rowBlocks, channels,
                   plan.samples);
        const GroupFinish layout = groupFinishOf(plan, inStages);
        launch(kernels.groupBackwardFinish(), groupFinishGrid(plan, layout), stream, w.partialA, w.partialB, floats(gamma), floats(beta), floats(saveMean),
               floats(saveInvStd), floats(dGamma), floats(dBeta), w.sampleSums, w.coef, channels, plan.samples, layout, invRows);
    } else {
        const bool byThread = finishByThread(plan);
        launch(kernels.backwardFinish(byThread), {finishBlocks(plan.samples * plan.channels, byThread), 1}, stream, w.partialA, w.partialB, floats(gamma),
               floats(beta), floats(saveMean), floats(saveInvStd), floats(dGamma), floats(dBeta), w.sampleSums, w.coef, plan.rowBlocks, channels, plan.samples,
               invRows);
    }
    if (plan.samples > 1)
        launch(kernels.sampleGradientSums(), {(channels + kSampleSumsChannels - 1) / kSampleSumsChannels, 1}, stream, w.sampleSums, floats(dGamma),
               floats(dBeta), channels, plan.samples);
}

void launchBatchNormForwardTraining(const BatchNormKernelPlan& plan,
                                    const Tensor& x,
                                    Tensor& y,
                                    const Tensor& gamma,
                                    const Tensor& beta,
                                    Tensor& runningMean,
                                    Tensor& runningVariance,
                                    Tensor& saveMean,
                                    Tensor& saveInvStd,
                                    double exponentialAverageFactor,
                                    double epsilon,
                                    const Tensor& workspace,
                                    Stream stream) {
    requireRows(y, plan, x, "y");
    launchBatchNormStatistics(plan, x, gamma, beta, runningMean, runningVariance, saveMean, saveInvStd, exponentialAverageFactor, epsilon,
                              workspace, stream);
    launchBatchNormApply(plan, x, y, workspace, stream);
}

void launchBatchNormForwardInference(const BatchNormKernelPlan& plan,
                                     const Tensor& x,
                                     Tensor& y,
                                     const Tensor& gamma,
                                     const Tensor& beta,
                                     const Tensor& runningMean,
                                     const Tensor& runningVariance,
                                     double epsilon,
                                     const Tensor& workspace,
                                     Stream stream) {
    requireRows(x, plan, x, "x");
    requireRows(y, plan, x, "y");
    launchBatchNormInferenceCoefficients(plan, x, gamma, beta, runningMean, runningVariance, epsilon, workspace, stream);
    launchBatchNormApply(plan, x, y, workspace, stream);
}

void launchInstanceNormForward(const BatchNormKernelPlan& plan,
                               const Tensor& x,
                               Tensor& y,
                               const Tensor& gamma,
                               const Tensor& beta,
                               Tensor& saveMean,
                               Tensor& saveInvStd,
                               double epsilon,
                               const Tensor& workspace,
                               Stream stream) {
    requireRows(y, plan, x, "y");
    launchBatchNormSampleStatistics(plan, x, gamma, beta, saveMean, saveInvStd, epsilon, workspace, stream);
    launchBatchNormApply(plan, x, y, workspace, stream);
}

void launchBatchNormBackward(const BatchNormKernelPlan& plan,
                             const Tensor& x,
                             const Tensor& dy,
                             std::optional<Tensor> dx,
                             const Tensor& gamma,
                             const Tensor& beta,
                             const Tensor& saveMean,
                             const Tensor& saveInvStd,
                             Tensor& dGamma,
                             Tensor& dBeta,
                             const Tensor& workspace,
                             Stream stream,
                             bool summed) {
    requireWorkspace(plan, workspace, x);
    requireRows(x, plan, x, "x");
    requireRows(dy, plan, x, "dy");
    if (dx.has_value())
        requireRows(dx.value(), plan, x, "dx");
    requireFp32Channels(gamma, plan.channels, x, "gamma");
    requireFp32Channels(beta, plan.channels, x, "beta");
    requireFp32Channels(saveMean, plan.samples * plan.channels, x, "saved mean");
    requireFp32Channels(saveInvStd, plan.samples * plan.channels, x, "saved inverse standard deviation");
    requireStream(x, stream);
    const Workspace w = carve(plan, workspace);
    const BatchNormPartition part = partitionOf(plan);
    if (!summed) {
        ScopedGpu scopedGpu(plan.gpuNum);
        launch(plan.kernels->backwardSums(), passGrid(plan), stream, rowsOf(x), rowsOf(dy), floats(gamma), floats(beta), floats(saveMean),
               floats(saveInvStd), w.partialA, w.partialB, part);
    }
    launchBatchNormBackwardFinish(plan, x, gamma, beta, saveMean, saveInvStd, dGamma, dBeta, workspace, stream);
    if (!dx.has_value())
        return;  // the parameter gradients alone
    ScopedGpu scopedGpu(plan.gpuNum);
    launch(plan.kernels->backwardApply(), passGrid(plan), stream, rowsOf(x), rowsOf(dy), rowsOf(dx.value()), w.coef, part);
}

}  // namespace ThorImplementation

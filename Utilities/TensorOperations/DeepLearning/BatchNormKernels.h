#pragma once

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/StageFusion.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

namespace ThorImplementation {

/**
 * Thor's batch normalization over the channels of channels-last rows: x is [rows, channels] (NHWC with rows = N * H * W),
 * each channel normalized by its mean and variance over all rows. FP16, BF16 or FP32 x, y, dy and dx (one type); FP32
 * scale, bias, running and saved statistics; FP32 arithmetic. Any number of channels (up to 2^24).
 *
 * An activation after the normalization runs in the same kernels, as an epilogue: the forward writes act(BN(x)), and the
 * backward takes the gradient of act(BN(x)), recomputing the pre-activation BN(x) from x (bit for bit what the forward
 * computed), so neither pass reads or writes the normalized value or the activation's input. The three kernels that
 * touch it (the apply, the backward sums, the backward apply) are templates on the epilogue: taken here for none, and for
 * one written from an expression by Utilities/Expression/BatchNormEpilogueKernels.h, which launches the pieces below around
 * its own.
 *
 * They are JIT kernels: BatchNormKernels.cuh is their text, taken as Utilities/Expression/AnnotatedKernels.h says. A plan
 * holds them, and each is compiled when it is first launched, or before by prepareBatchNormKernels (one compile a kernel in
 * the process while one exists).
 *
 * The passes over the rows load 16-byte packets of a row (BatchNormKernelForm::Packets: a row a whole number of
 * packets, the tensors 16-byte aligned) or single elements (Elements: any channel count and alignment). Their blocks
 * each take a slice of at most 32 packets of the channels and a block of contiguous rows; a thread keeps one column.
 *
 * Training forward, three launches:
 *   1. Statistics: a thread four rows in flight. A block's threads shift a channel by one value (the channel's in the
 *      block's first row), so their sums add: a partial mean and M2 per row block and channel (the workspace).
 *   2. Finish: a warp a channel (of a sample) joins the partials in a fixed order (their moments about one shift, the
 *      channel's mean in row block 0, add) -- a thread a channel where there are at most four row blocks, as many
 *      samples leave each sample: the mean, 1 / sqrt(variance + epsilon) (saved, as cuDNN saves them), the running
 *      statistics (running = (1 - factor) * running + factor * batch, the variance unbiased), and the channel's
 *      coefficient a = gamma * invStd.
 *   3. Apply: y = act(a * (x - mean) + beta), one read of x and one write of y, each row block's rows last to first
 *      (what the statistics launch left in L2 first).
 * Backward, three launches: per channel sums of g = dy * act'(a * (x - mean) + beta) and g * xhat (partials, then a warp
 * or a thread a channel as in the forward's finish), which are dbias and dscale; then dx = a * (g - dbias / rows - xhat * dscale / rows), one read of x and dy
 * and one write, in the apply's order. Without a dx the backward is its first two launches.
 * The forward on the running statistics: the coefficients, then the apply.
 *
 * Instance and group normalization run on the same passes (planInstanceNormKernels, planGroupNormKernels): each sample
 * of a batch normalized on its own, by a channel's statistics or by a group of channels'. Only the finishes differ.
 *
 * Every sum is in a fixed order: the results are the same bits run to run on one GPU for one plan.
 */

enum class BatchNormKernelForm : uint32_t { Packets = 0, Elements = 1 };

inline constexpr uint64_t kBatchNormMaxChannels = uint64_t{1} << 24;

// FP16, BF16 or FP32 rows of 1 to kBatchNormMaxChannels channels.
[[nodiscard]] bool batchNormKernelsCover(DataType dataType, uint64_t channels);

class BatchNormKernels;  // the compiled kernels of a type and form (BatchNormKernels.cpp)

struct BatchNormKernelPlan {
    DataType dtype = DataType::BF16;
    uint32_t samples = 1;         // tensors normalized each on its own (instance normalization); batch normalization: 1
    uint64_t rows = 0;            // rows a sample
    uint64_t channels = 0;
    uint32_t groupChannels = 1;   // channels that share statistics (group normalization: channels / groups); 1: each its own
    uint32_t groupFinishStages = 0;  // the tuning's (group normalization's finishes: 0 the rule's, 1 or 2 launches)
    BatchNormKernelForm form = BatchNormKernelForm::Packets;
    uint32_t vec = 0;             // elements a packet (16 bytes, or 1 in the element form)
    uint32_t packets = 0;         // packets a row
    uint32_t slicePackets = 0;    // packets of a block's slice of the channels
    uint32_t slices = 0;          // slices of the channels
    uint32_t rowBlocks = 0;       // blocks of contiguous rows
    uint64_t rowsPerBlock = 0;    // rows a row block takes (the last may take fewer)
    uint32_t statsBlocks = 0;     // blocks of a pass over the rows: rowBlocks * slices
    uint64_t workspaceBytes = 0;  // partials and coefficients (all the samples')
    int gpuNum = -1;
    bool applyInOrder = false;    // the apply passes take a row block's rows first to last (the tuning's)
    std::shared_ptr<const BatchNormKernels> kernels;
};

// Overrides of the plan's rule, for measuring (the benchmark's sweep): 0 or false keeps the rule's choice. The results
// are the same values under any tuning (the sums' order, so their last bits, follow the partition).
struct BatchNormKernelTuning {
    uint32_t slicePackets = 0;             // packets of a slice of the channels, at most (1 to 32)
    uint32_t blocksPerMultiprocessor = 0;  // blocks of a pass over the rows an SM (the rule: 2, one wave; 1 when small)
    bool applyInOrder = false;             // the apply passes first to last (the rule: last to first)
    uint32_t groupFinishStages = 0;        // group normalization's finishes in 1 or 2 launches (BatchNormKernels.cuh's GroupFinish)
};

// packetsAllowed false: the element form whatever the channel count (for tensors not 16-byte aligned, and to measure).
[[nodiscard]] BatchNormKernelPlan planBatchNormKernels(DataType dtype, uint64_t rows, uint64_t channels, int gpuNum,
                                                       bool packetsAllowed = true, const BatchNormKernelTuning& tuning = {});

// Instance normalization on the same kernels: `samples` tensors of [rowsPerSample, channels], one after another in
// memory (channels-last [N, spatial..., C]: a sample's rows are its spatial positions), each normalized with statistics
// of its own, per channel, and one gamma and beta for all. The samples share a wave of blocks. 1 to 65535 samples.
// What takes such a plan: launchBatchNormSampleStatistics, launchInstanceNormForward, launchBatchNormApply and the
// backward (whose dgamma and dbeta are the sums over the samples); the running-statistics launches take one sample.
// Saved statistics are [samples, channels].
[[nodiscard]] BatchNormKernelPlan planInstanceNormKernels(DataType dtype, uint64_t samples, uint64_t rowsPerSample, uint64_t channels,
                                                          int gpuNum, bool packetsAllowed = true, const BatchNormKernelTuning& tuning = {});

// The launches a plan is for.
struct BatchNormKernelUse {
    bool statistics = true;          // a forward on its rows' own statistics
    bool runningStatistics = false;  // a forward on the running statistics
    bool backward = false;           // of those
    bool epilogue = false;           // BatchNormEpilogueKernels has the apply, the backward sums and the backward apply
    bool backwardMayFuse = false;    // the backward apply may be in a kernel with other layers' (fusableBatchNormBackwardApply)
};
// Compiles now the kernels those launches take, so that no batch waits for one.
void prepareBatchNormKernels(const BatchNormKernelPlan& plan, const BatchNormKernelUse& use);

// The pieces, for kernels compiled elsewhere with an epilogue (BatchNormEpilogueKernels): the plan's partition as the
// kernels take it, the workspace's arrays, the check of a [rows, channels] tensor, and the launches that take no
// epilogue.
struct BatchNormPartition {  // BatchNormKernels.cuh's Partition, passed to its kernels by value
    unsigned long long rows;
    unsigned long long rowsPerBlock;
    uint32_t packets;
    uint32_t slicePackets;
    uint32_t slices;
    uint32_t rowBlocks;
    uint32_t applyInOrder;
};
struct BatchNormWorkspaceView {
    float* partialA;  // [channels, rowBlocks]: the backward sums' g
    float* partialB;  // [channels, rowBlocks]: the backward sums' g * xhat
    float* coef;      // the apply's coefficients (three [channels] arrays), or the backward apply's (six)
};
[[nodiscard]] BatchNormPartition batchNormPartition(const BatchNormKernelPlan& plan);
[[nodiscard]] BatchNormWorkspaceView batchNormWorkspaceView(const BatchNormKernelPlan& plan, const Tensor& workspace, const Tensor& x);
// The type of FP16, BF16 or FP32 rows in the kernels' text.
[[nodiscard]] const char* batchNormElementType(DataType dtype);
// Throws std::invalid_argument unless tensor is the plan's type, [rows, channels] on x's GPU, and aligned for the form.
void requireBatchNormRows(const BatchNormKernelPlan& plan, const Tensor& tensor, const Tensor& x, const char* name);

// The training forward's statistics: the saved and running statistics, and the apply's coefficients in the workspace.
// summed: a fused kernel has made the partials (fusableBatchNormStatistics), which are then only finished.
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
                               bool summed = false);
// The same for each sample on its own (an instance normalization plan; any plan): the saved statistics, [samples,
// channels], and the apply's coefficients. No running statistics.
void launchBatchNormSampleStatistics(const BatchNormKernelPlan& plan,
                                     const Tensor& x,
                                     const Tensor& gamma,
                                     const Tensor& beta,
                                     Tensor& saveMean,
                                     Tensor& saveInvStd,
                                     double epsilon,
                                     const Tensor& workspace,
                                     Stream stream,
                                     bool summed = false);
// The apply's coefficients from the running statistics.
void launchBatchNormInferenceCoefficients(const BatchNormKernelPlan& plan,
                                          const Tensor& x,
                                          const Tensor& gamma,
                                          const Tensor& beta,
                                          const Tensor& runningMean,
                                          const Tensor& runningVariance,
                                          double epsilon,
                                          const Tensor& workspace,
                                          Stream stream);
// The backward apply's coefficients for a forward that used the running statistics (validation, a partial batch): dx =
// a * g, the statistics constants. No parameter gradients.
void launchBatchNormRunningBackwardCoefficients(const BatchNormKernelPlan& plan,
                                                const Tensor& x,
                                                const Tensor& gamma,
                                                const Tensor& beta,
                                                const Tensor& runningMean,
                                                const Tensor& runningVariance,
                                                double epsilon,
                                                const Tensor& workspace,
                                                Stream stream);
// The coefficients in the workspace as a tensor, FP32 [samples * 3 * channels], or the backward apply's [samples * 6 *
// channels]: its start.
[[nodiscard]] Tensor batchNormApplyCoefficients(const BatchNormKernelPlan& plan, const Tensor& workspace, bool backward = false);
// What the passes that sum the rows leave for the finishes, as tensors on the workspace's memory: the statistics' means and
// M2s, or the backward sums' g and g * xhat.
struct BatchNormPartials {
    Tensor first, second;
};
[[nodiscard]] BatchNormPartials batchNormPartials(const BatchNormKernelPlan& plan, const Tensor& workspace);
// The passes that sum the rows in the kernel stitcher's form (KernelStitcher.h), their tensors so named: kernels before the
// statistics are fused at its loads of x, kernels before the backward sums at its loads of dy. What they make is summed as it
// was made, in FP32, where the applies read it rounded to the rows' type. epilogue: as below.
struct BatchNormStatisticsFusion {
    std::string x, partial_mean, partial_m2;
};
struct BatchNormBackwardSumsFusion {
    std::string x, dy, gamma, beta, mean, inv_std, partial_g, partial_gx;
};
[[nodiscard]] FusableKernel fusableBatchNormStatistics(const BatchNormKernelPlan& plan, const BatchNormStatisticsFusion& sums);
[[nodiscard]] FusableKernel fusableBatchNormBackwardSums(const BatchNormKernelPlan& plan, const BatchNormBackwardSumsFusion& sums, const std::string& epilogue = {});
// The applies in that form. Kernels before the forward's are fused at its load of x, kernels after either at its store.
// Before the backward's there are none: the backward sums read dy first. epilogue: an activation's text, a struct Epilogue as BatchNormEpilogueKernels writes it (empty: none).
struct BatchNormApplyFusion {
    std::string x, coefficients, y;
};
struct BatchNormBackwardApplyFusion {
    std::string x, dy, coefficients, dx;
};
[[nodiscard]] FusableKernel fusableBatchNormApply(const BatchNormKernelPlan& plan, const BatchNormApplyFusion& apply, const std::string& epilogue = {});
[[nodiscard]] FusableKernel fusableBatchNormBackwardApply(const BatchNormKernelPlan& plan, const BatchNormBackwardApplyFusion& apply,
                                                          const std::string& epilogue = {});
// y = a * (x - mean) + beta from the workspace's coefficients (no activation).
void launchBatchNormApply(const BatchNormKernelPlan& plan, const Tensor& x, Tensor& y, const Tensor& workspace, Stream stream);
// dGamma, dBeta (written, not added to) and the backward apply's coefficients, from the backward sums in the workspace.
void launchBatchNormBackwardFinish(const BatchNormKernelPlan& plan,
                                   const Tensor& x,
                                   const Tensor& gamma,
                                   const Tensor& beta,
                                   const Tensor& saveMean,
                                   const Tensor& saveInvStd,
                                   Tensor& dGamma,
                                   Tensor& dBeta,
                                   const Tensor& workspace,
                                   Stream stream);

// Group normalization on the same kernels: as instance normalization, with the statistics of a sample taken over
// groups of channels / `groups` neighbouring channels and all the sample's rows (one mean and variance a group of a
// sample), and a gamma and beta a channel. `groups` divides `channels`; groups == channels is instance normalization,
// groups == 1 one mean and variance a sample. The passes over the rows are instance normalization's, launch for
// launch; the finishes join each group's channels (BatchNormKernels.cuh). The same launches take the plan:
// launchInstanceNormForward and launchBatchNormBackward (and BatchNormEpilogueKernels' with an activation). Saved
// statistics are [samples, channels], a group's value at each of its channels.
[[nodiscard]] BatchNormKernelPlan planGroupNormKernels(DataType dtype, uint64_t samples, uint64_t rowsPerSample, uint64_t channels,
                                                       uint64_t groups, int gpuNum, bool packetsAllowed = true,
                                                       const BatchNormKernelTuning& tuning = {});

// Batch normalization with no activation, whole. x, y: [rows, channels] (at least rows * channels elements), 16-byte
// aligned in the packet form. gamma, beta, runningMean, runningVariance, saveMean, saveInvStd: FP32 [channels].
// exponentialAverageFactor in [0, 1]; epsilon > 0. workspace: plan.workspaceBytes, 16-byte aligned, for this call
// alone. All on the plan's GPU.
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
                                    Stream stream);

// The forward on the running statistics.
void launchBatchNormForwardInference(const BatchNormKernelPlan& plan,
                                     const Tensor& x,
                                     Tensor& y,
                                     const Tensor& gamma,
                                     const Tensor& beta,
                                     const Tensor& runningMean,
                                     const Tensor& runningVariance,
                                     double epsilon,
                                     const Tensor& workspace,
                                     Stream stream);

// Instance or group normalization (planInstanceNormKernels, planGroupNormKernels): each sample with its own statistics,
// training and inference alike. saveMean, saveInvStd: FP32 [samples, channels], written (the backward reads them).
void launchInstanceNormForward(const BatchNormKernelPlan& plan,
                               const Tensor& x,
                               Tensor& y,
                               const Tensor& gamma,
                               const Tensor& beta,
                               Tensor& saveMean,
                               Tensor& saveInvStd,
                               double epsilon,
                               const Tensor& workspace,
                               Stream stream);

// dy: the gradient of the forward's output. saveMean, saveInvStd: what the training forward saved. dGamma, dBeta: FP32
// [channels], written (not added to). dx: nullopt when only the parameter gradients are wanted (no pass writes a dx
// then). summed: a fused kernel has made the partials (fusableBatchNormBackwardSums).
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
                             bool summed = false);

}  // namespace ThorImplementation

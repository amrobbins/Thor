#pragma once

// The direct depthwise convolution kernels of rank 2 and 3 on dense channels-last tensors (DirectConvNdSource.h),
// compiled for a device and launched: the forward (which is also the gradient of x, on DirectConvNd::inputGradientSpec)
// and the gradient kernel with its finish. Not used by the Convolution2d and Convolution3d layers yet: those run
// cuDNN until the backward is measured too (benchmarks/ConvNdKernelBenchmark.cpp).

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/DirectConv1d.h"
#include "Utilities/Expression/DirectConvNdSource.h"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace ThorImplementation {

class DirectConvNdForward {
   public:
    struct Launch {
        uint32_t grid_blocks = 0;
        uint32_t steps_per_lane = 0;  // outputs along the first spatial axis a lane takes
        uint64_t lanes = 0;           // lanes of one batch item
    };

    // The rule's lanes are at least this many steps.
    static constexpr uint32_t kMinLaneSteps = 2;

    // Compiles the kernel for spec on device_num (NVRTC, at construction). Throws std::invalid_argument for a spec
    // the kernel does not have (DirectConvNd::validate, DirectConvNd::forwardLayout) and std::runtime_error where
    // the device holds no block of the kernel.
    DirectConvNdForward(const DirectConvNd::ForwardSpec& spec, int device_num);
    ~DirectConvNdForward();
    DirectConvNdForward(const DirectConvNdForward&) = delete;
    DirectConvNdForward& operator=(const DirectConvNdForward&) = delete;

    // y for the first active_rows batch items. Nothing of the other batch items is read or written.
    //   x                 at least active_rows * (the input's spatial sizes) * C elements, channels last, aligned to
    //                     its packet
    //   y                 at least active_rows * (the output's spatial sizes) * C elements, the same
    //   filter            C * (the kernel's sizes) elements: [C, kernel..., 1]
    //   channel_operands  one [C] tensor per epilogue channel operand
    void run(const Tensor& x,
             const Tensor& filter,
             const std::vector<Tensor>& channel_operands,
             Tensor& y,
             uint64_t active_rows,
             Stream& stream) const;

    // The launch run() makes: active_rows * lanes * layout().blocks_per_lane blocks. The rule: the lanes, each at
    // least kMinLaneSteps steps, with the least
    //     ceil(blocks / blocks the device holds at once) * (steps a lane + rows a lane loads before its first step)
    // and the fewest lanes of those. Blocks of one launch all take as long, so a launch runs in that many rounds of
    // one block's time, and one block more than a round holds costs a round. From zip 2102's run of the ring kernel
    // (lanes of 2, 4, 8 and 16 steps and the first rule's, 44 rows): this rule's choice among those is 10 % faster
    // than the first rule's (geometric mean; 60 % at the most, 3 % slower at the worst) and within 2 % of the best
    // of them (16 % at the worst). With setStepsPerLane a lane is that many steps.
    [[nodiscard]] Launch launchFor(uint64_t active_rows) const;

    // Tuning: the steps a lane takes; 0: the rule.
    void setStepsPerLane(uint32_t steps);

    [[nodiscard]] const DirectConvNd::ForwardSpec& spec() const { return spec_; }
    [[nodiscard]] const std::string& source() const { return source_.source; }
    [[nodiscard]] const DirectConvNd::ForwardLayout& layout() const { return source_.layout; }
    [[nodiscard]] uint64_t residentBlocks() const { return kernel_.resident_blocks; }
    [[nodiscard]] uint32_t blocksPerSm() const { return kernel_.blocks_per_sm; }
    [[nodiscard]] uint32_t smCount() const { return kernel_.sm_count; }
    [[nodiscard]] uint32_t registersPerThread() const { return kernel_.registers_per_thread; }
    [[nodiscard]] double compileMilliseconds() const { return kernel_.compile_ms; }

   private:
    DirectConvNd::ForwardSpec spec_;
    DirectConvNd::ForwardSource source_;
    int device_num_ = 0;
    DirectConv1dKernel kernel_;
    uint32_t steps_per_lane_ = 0;  // 0: the rule
};

// The gradient kernel (DirectConvNd::GradientSpec) and the finish of its sums: dZ, dW and dBias from x and dY.
class DirectConvNdGradient {
   public:
    struct Launch : DirectConvNdForward::Launch {
        uint32_t rows_per_set = 1;  // batch items a thread takes one after another, into one set of sums
        bool loop_kernel = false;   // the launch is of the kernel with the loop over them (GradientSource::rows_source):
                                    // every launch of several items a set, and with setLoopKernel every launch
        uint64_t sets = 0;          // sets of sums the launch stores; 0 without filter_gradient
    };

    // Compiles the kernels for spec on device_num. Throws as DirectConvNdForward does (DirectConvNd::validate,
    // DirectConvNd::emitGradient).
    DirectConvNdGradient(const DirectConvNd::GradientSpec& spec, int device_num);
    ~DirectConvNdGradient();
    DirectConvNdGradient(const DirectConvNdGradient&) = delete;
    DirectConvNdGradient& operator=(const DirectConvNdGradient&) = delete;

    // For the first active_rows batch items; nothing of the others is read or written.
    //   x, filter, channel_operands   the forward's
    //   dy       the gradient of the forward's y: its size and dtype
    //   dz       as dy; written where storesDz(), else not touched
    //   dw       [C, kernel..., 1] of filter_gradient_dtype, overwritten; with filter_gradient, else not touched
    //   dbias    [C] of bias_gradient_dtype, overwritten; where biasGradient(), else not touched
    //   scratch  at least scratchElements(active_rows) FP32 elements (stream scratch pool material); with
    //            filter_gradient, else not touched
    // Two launches with filter_gradient (the kernel, the finish), else one. On zero active rows nothing is launched
    // and dw and dbias are not written.
    void run(const Tensor& x,
             const Tensor& filter,
             const std::vector<Tensor>& channel_operands,
             const Tensor& dy,
             Tensor& dz,
             Tensor& dw,
             Tensor& dbias,
             Tensor& scratch,
             uint64_t active_rows,
             Stream& stream) const;

    // FP32 elements of scratch a run on active_rows batch items needs: its sets of taps + 1 sums a channel (0 without
    // filter_gradient).
    [[nodiscard]] uint64_t scratchElements(uint64_t active_rows) const;
    // The kernel's launch. Its lanes: DirectConvNdForward::launchFor's rule on this kernel's blocks (measured on this
    // kernel too: within 2.4 % of the best of three lane lengths by the geometric mean of 46 rows without an
    // activation, zip 2116, and 2.2 % of 42 with ReLU, zip 2114).
    //
    // Then, at rank 2 and with sums, whether threads take several batch items into one set (the second kernel):
    //   - a launch of one lane a batch item and at least DirectConvNd::kGradientRowsMinRounds rounds of the device;
    //   - a launch of several lanes and at least DirectConvNd::kGradientOneLaneMinRounds rounds, which then takes
    //     one lane;
    // each with the most batch items a set, up to DirectConvNd::kGradientMaxRowsPerSet, for which the second kernel's
    // rounds at one lane times those items are what they are at one item, and only where that is two or more. Six
    // rounds of a walk are then one round of six walks with a sixth of the sets.
    // Measured (zip 2119; Log36), second kernel against this one at one item a set: 7x7 on 1024 channels with ReLU
    // 170 us for 190 in BF16 and 205 for 271 in FP32 (six items); 9x9 on 384 without an activation 55 for 74 in FP32,
    // 86 for 85 in BF16 (three); 3x3 on 1024 with ReLU at one lane and two items 101 for 107 and 206 for 242 at
    // four lanes. The bounds are read from those rows: under three rounds two items a set were 2 to 5 % faster on
    // three rows and 12 % slower on one (7x7 at 14 wide in BF16, its second kernel at 255 registers), and a launch
    // of 2.3 rounds at two lanes was 16 % slower in BF16 at one (7x7 on 384 without an activation). Rank 3 stays at
    // one item: its second kernel's walk was the slow one in those runs (DirectConvNd::emitGradient has what the SASS
    // showed and what the second kernel does about it since; this rule waits for that kernel's next run).
    // grid_blocks is ceil(active_rows / rows_per_set) * lanes * layout().blocks_per_lane.
    // The second kernel is compiled when a launch first asks for it (here, in run and in prepare).
    [[nodiscard]] Launch launchFor(uint64_t active_rows) const;
    // Compiles what a run on active_rows batch items needs that construction left: for a layer to call where it
    // compiles, so that no run does.
    void prepare(uint64_t active_rows) const;
    // Tuning: the steps a lane takes; the batch items a thread takes (with any lanes; 1 is the lanes rule's launch).
    // 0: the rule. setLoopKernel: every launch is of the second kernel, the launches of one item a set too, and the
    // lanes rule is of its blocks (the measurement of the second kernel's walk against the first's).
    void setStepsPerLane(uint32_t steps);
    void setRowsPerSet(uint32_t rows);
    void setLoopKernel(bool every_launch);

    [[nodiscard]] const DirectConvNd::GradientSpec& spec() const { return spec_; }
    [[nodiscard]] const std::string& source() const { return source_.source; }
    [[nodiscard]] const DirectConvNd::ForwardLayout& layout() const { return source_.layout; }
    [[nodiscard]] bool storesDz() const { return source_.stores_dz; }
    [[nodiscard]] bool biasGradient() const { return source_.bias_gradient; }
    // Of the kernel a launch runs; without a launch, of the one-item kernel.
    [[nodiscard]] uint32_t blocksPerSm() const { return kernel_.blocks_per_sm; }
    [[nodiscard]] uint64_t residentBlocks() const { return kernel_.resident_blocks; }
    [[nodiscard]] uint32_t registersPerThread() const { return kernel_.registers_per_thread; }
    [[nodiscard]] uint32_t blocksPerSm(const Launch& launch) const { return kernelOf(launch).blocks_per_sm; }
    [[nodiscard]] uint64_t residentBlocks(const Launch& launch) const { return kernelOf(launch).resident_blocks; }
    [[nodiscard]] uint32_t registersPerThread(const Launch& launch) const { return kernelOf(launch).registers_per_thread; }
    // Of the kernels compiled so far.
    [[nodiscard]] double compileMilliseconds() const;

   private:
    DirectConvNd::GradientSpec spec_;
    DirectConvNd::GradientSource source_;
    int device_num_ = 0;
    DirectConv1dKernel kernel_;
    DirectConv1dKernel finish_;  // no module without filter_gradient
    // The kernel with the loop over batch items: compiled by the first launch that asks for it.
    const DirectConv1dKernel& rowsKernel() const;
    const DirectConv1dKernel& kernelOf(const Launch& launch) const { return launch.loop_kernel ? rowsKernel() : kernel_; }
    mutable std::once_flag rows_kernel_once_;
    mutable DirectConv1dKernel rows_kernel_;
    mutable std::atomic<bool> rows_kernel_compiled_{false};
    uint32_t steps_per_lane_ = 0;  // 0: the rule
    uint32_t rows_per_set_ = 0;    // 0: the rule
    bool loop_kernel_ = false;     // every launch is of the second kernel
};

}  // namespace ThorImplementation

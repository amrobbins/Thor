#pragma once

// The direct convolution kernels of rank 2 and 3 on dense channels-last tensors (DirectConvNdSource.h),
// compiled for a device and launched: the forward (which is also the gradient of x, on DirectConvNd::inputGradientSpec)
// and the gradient kernel with its finish. And the same three of a sequence's groups on packed ragged rows
// (DirectConvNd::ForwardSpec::ragged; runRagged). The depthwise Convolution2d and Convolution3d layers run on them
// (DirectConvNdStage.h); the kernels also take groups of several channels, which a layer runs where they are faster
// than cuDNN on its operands when it is placed (ConvNdLayerContest.h; thor_convnd_kernel_benchmark and
// thor_conv_production_benchmark measure them).

#include "DeepLearning/Implementation/Tensor/Tensor.h"
#include "Utilities/Common/Stream.h"
#include "Utilities/Expression/DirectConv1d.h"
#include "Utilities/Expression/DirectConvNdSource.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ThorImplementation {

// The scale and the amax of an FP8 output (DirectConvNd::ForwardSpec::output_dtype of FP8 E4M3 or E5M2), as cuBLASLt's
// FP8 GEMM has them for its output (thor/Rounding.h, "The scaled store and its amax"): y holds toE4m3(value * scale),
// satfinite, and the launch leaves the largest |value| of what it stored in amax. Each is one FP32 element on the
// kernel's GPU; the scale is read by the launch on its stream, and the amax is zeroed and then written on it.
struct DirectConvFp8Store {
    Tensor scale;
    Tensor amax;
};

class DirectConvNdForward {
   public:
    struct Launch {
        uint32_t grid_blocks = 0;
        uint32_t steps_per_lane = 0;  // outputs along the first spatial axis a lane takes (on ragged rows, values)
        uint64_t lanes = 0;           // lanes of one batch item (on ragged rows, of the active values)
    };

    // The rule's lanes are at least this many steps.
    static constexpr uint32_t kMinLaneSteps = 2;

    // Compiles the kernel for spec on device_num (NVRTC, at construction); for a forward in parts
    // (DirectConvNd::ForwardForm::Parts: the spec's form, or the rule's for a filter no one thread holds, 11 x 11 and
    // 5 x 5 x 5 among them), every kernel of DirectConvNd::forwardParts. Throws std::invalid_argument
    // for a spec the kernel does not have (DirectConvNd::validate, DirectConvNd::forwardLayout,
    // DirectConvNd::forwardParts) and std::runtime_error where the device holds no block of a kernel.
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
    // With groups of several channels C is y's channels, x has DirectConvNd::inputChannels(spec) of them, and the
    // filter is [C, kernel..., channels_per_group] (DirectConvNd::filterElements; for the gradient of x, the
    // forward's filter).
    //   partial           a forward in parts whose y is not FP32: at least partialElements(active_rows) FP32 elements,
    //                     where its kernels keep their sums between them, one launch after another on the stream.
    //                     What it held is not read, and what it holds after is of no use. Not read otherwise.
    //   kept_sums         with DirectConvNd::ForwardSpec::kept_sums, and only then: y's elements of that dtype, in
    //                     y's order and aligned as y is, where every output's sum is stored as it is, before the
    //                     channel operands and the epilogue
    //   fp8_store         with an FP8 output dtype, and only then: y's scale and amax (DirectConvFp8Store)
    void run(const Tensor& x,
             const Tensor& filter,
             const std::vector<Tensor>& channel_operands,
             Tensor& y,
             uint64_t active_rows,
             Stream& stream,
             Tensor* partial = nullptr,
             Tensor* kept_sums = nullptr,
             const DirectConvFp8Store* fp8_store = nullptr) const;

    // A spec of packed ragged rows (DirectConvNd::ForwardSpec::ragged; run is for the others): y for the first
    // active_values values, which the first num_rows rows of offsets partition. Nothing past them is read or written.
    //   x                 at least active_values * DirectConvNd::inputChannels(spec) elements, [A, C_in], aligned to
    //                     its packet
    //   offsets           at least num_rows + 1 elements of the spec's offsets dtype; offsets[0] is 0 and
    //                     offsets[num_rows] is active_values
    //   filter            DirectConvNd::filterElements(spec) elements: the GEMM's layout [C_in, R * m] with
    //                     filter_transposed (the ragged mixing layer's), else [C, R, channels_per_group]
    //   y                 at least active_values * C elements, [A, C], aligned to its packet
    //   channel_operands, partial   as run's; partialElements(active_values)
    //   kept_sums         with DirectConvNd::ForwardSpec::kept_sums, and only then: at least active_values * C elements
    //                     of that dtype, [A, C], where every output's sum is stored as it is
    //   fp8_store         as run's
    void runRagged(const Tensor& x,
                   const Tensor& offsets,
                   const Tensor& filter,
                   const std::vector<Tensor>& channel_operands,
                   Tensor& y,
                   uint64_t active_values,
                   uint64_t num_rows,
                   Stream& stream,
                   Tensor* partial = nullptr,
                   Tensor* kept_sums = nullptr,
                   const DirectConvFp8Store* fp8_store = nullptr) const;

    // The FP32 elements run needs in `partial` for active_rows batch items (on ragged rows, runRagged for that many
    // active values): one for every element of y, for a forward in parts whose y is not FP32. 0 otherwise: one kernel
    // keeps its sums in registers, and an FP32 y holds the parts' sums itself until the last part stores its results
    // over them.
    [[nodiscard]] uint64_t partialElements(uint64_t active_rows) const;
    // The same of the object of `spec`, without its kernels (nothing is compiled). Throws as forwardParts does.
    [[nodiscard]] static uint64_t partialElementsOf(const DirectConvNd::ForwardSpec& spec, uint64_t active_rows);

    // The launch run() makes: active_rows * lanes * layout().blocks_per_lane blocks. The rule: the lanes, each at
    // least kMinLaneSteps steps, with the least
    //     ceil(blocks / blocks the device holds at once) * (steps a lane + rows a lane loads before its first step)
    // and the fewest lanes of those. Blocks of one launch all take as long, so a launch runs in that many rounds of
    // one block's time, and one block more than a round holds costs a round. From zip 2102's run, of the ring kernel
    // there was then (lanes of 2, 4, 8 and 16 steps and the first rule's, 44 rows): this rule's choice among those is 10 % faster
    // than the first rule's (geometric mean; 60 % at the most, 3 % slower at the worst) and within 2 % of the best
    // of them (16 % at the worst). With setStepsPerLane a lane is that many steps.
    // On ragged rows the argument is the active values, which are the one walk there is: the launch runRagged makes,
    // lanes * layout().blocks_per_lane blocks by the same rule (a lane's cost there is also a window for each row it
    // has values of, which the host does not know: not counted. Not measured on a device yet).
    [[nodiscard]] Launch launchFor(uint64_t active_rows) const;

    // Tuning: the steps a lane takes; 0: the rule. Every part's.
    void setStepsPerLane(uint32_t steps);

    // A forward in parts: the kernels of the filter's earlier taps, in the order they run before this object's own,
    // which has the filter's last taps and the epilogue. Each is launched by its own rule. What this class says of a
    // kernel (source, layout, launchFor, the blocks and registers) is of the last.
    [[nodiscard]] const std::vector<std::unique_ptr<DirectConvNdForward>>& earlierParts() const { return earlier_parts_; }

    [[nodiscard]] const DirectConvNd::ForwardSpec& spec() const { return spec_; }
    [[nodiscard]] const std::string& source() const { return source_.source; }
    [[nodiscard]] const DirectConvNd::ForwardLayout& layout() const { return source_.layout; }
    [[nodiscard]] uint64_t residentBlocks() const { return kernel_.resident_blocks; }
    [[nodiscard]] uint32_t blocksPerSm() const { return kernel_.blocks_per_sm; }
    [[nodiscard]] uint32_t smCount() const { return kernel_.sm_count; }
    [[nodiscard]] uint32_t registersPerThread() const { return kernel_.registers_per_thread; }
    // What the kernel compiled to before a register trim gave it fewer (DirectConv1d.h); 0: not trimmed.
    [[nodiscard]] uint32_t untrimmedRegistersPerThread() const { return kernel_.untrimmed_registers_per_thread; }
    [[nodiscard]] uint32_t localBytesPerThread() const { return kernel_.local_bytes_per_thread; }
    // The loaded function of the kernel that stores y (diagnostics: two objects of one source on one GPU share a
    // module while either lives, and have the same).
    [[nodiscard]] uintptr_t kernelFunction() const { return reinterpret_cast<uintptr_t>(kernel_.function); }
    // Of every kernel.
    [[nodiscard]] double compileMilliseconds() const;

   private:
    // parts: DirectConvNd::forwardParts(spec).
    DirectConvNdForward(const std::vector<DirectConvNd::ForwardSpec>& parts, const DirectConvNd::ForwardSpec& spec, int device_num);
    // run's and runRagged's: the tensors checked, then every kernel launched. offsets: null on a dense spec, where
    // `active` is the batch items; else the active values, with num_rows.
    void launchAll(const Tensor& x,
                   const Tensor* offsets,
                   const Tensor& filter,
                   const std::vector<Tensor>& channel_operands,
                   Tensor& y,
                   uint64_t active,
                   uint64_t num_rows,
                   Stream& stream,
                   Tensor* partial,
                   Tensor* kept_sums,
                   const DirectConvFp8Store* fp8_store) const;
    // This object's kernel alone, on tensors launchAll has checked. partial: where a part's sums are, null for one
    // kernel. kept_sums: where the kernel that stores y keeps the sums, null without them. y_scale, y_amax: an FP8
    // y's, for the kernel that stores it, null otherwise. offsets, active, num_rows: launchAll's.
    void launchKernel(const void* x,
                      const void* offsets,
                      const void* filter,
                      const std::vector<const void*>& operands,
                      void* y,
                      void* partial,
                      void* kept_sums,
                      const void* y_scale,
                      void* y_amax,
                      uint64_t active,
                      uint64_t num_rows,
                      Stream& stream) const;

    std::vector<std::unique_ptr<DirectConvNdForward>> earlier_parts_;
    DirectConvNd::ForwardSpec spec_;
    DirectConvNd::ForwardSource source_;
    int device_num_ = 0;
    DirectConv1dKernel kernel_;
    uint32_t steps_per_lane_ = 0;  // 0: the rule
};

// The gradient of x of a forward, from dZ: the forward kernels of DirectConvNd::inputGradientSpecs, each launched on
// dZ and the forward's filter into the same dX. One kernel for all but a strided filter no thread holds whole, which
// is a kernel a class of dX's elements.
class DirectConvNdInputGradient {
   public:
    // Compiles the kernels of forward's gradient of x on device_num. Throws as DirectConvNd::inputGradientSpecs and
    // DirectConvNdForward do. kernels: a strided gradient's, to measure (inputGradientSpecs').
    DirectConvNdInputGradient(const DirectConvNd::ForwardSpec& forward, int device_num,
                              DirectConvNd::StridedGradientKernels kernels = DirectConvNd::StridedGradientKernels::Rule);

    // dx[active_rows, forward's input size, forward's input channels] = the gradient of x given
    // dz[active_rows, forward's output size, C] and the forward's filter. Rows past active_rows are not written. dz and dx must not overlap.
    // partial: at least partialElements(active_rows) FP32 elements where that is not 0 (DirectConvNdForward::run's).
    void run(const Tensor& dz, const Tensor& filter, Tensor& dx, uint64_t active_rows, Stream& stream, Tensor* partial = nullptr) const;
    // Of a forward on packed ragged rows: dx [A, forward's input channels] from dz [A, C], the forward's offsets and
    // its filter (DirectConvNdForward::runRagged's operands; partialElements(active_values)).
    void runRagged(const Tensor& dz,
                   const Tensor& offsets,
                   const Tensor& filter,
                   Tensor& dx,
                   uint64_t active_values,
                   uint64_t num_rows,
                   Stream& stream,
                   Tensor* partial = nullptr) const;
    // The FP32 elements run needs in `partial`: one for every element of dX where it is taken in parts of the filter
    // (an 11 x 11 or 5 x 5 x 5 filter at strides of 1) and is not FP32; else 0.
    [[nodiscard]] uint64_t partialElements(uint64_t active_rows) const;

    [[nodiscard]] const std::vector<std::unique_ptr<DirectConvNdForward>>& kernels() const { return kernels_; }
    [[nodiscard]] double compileMilliseconds() const;

   private:
    std::vector<std::unique_ptr<DirectConvNdForward>> kernels_;
};

// The gradient kernel (DirectConvNd::GradientSpec) and the finish of its sums: dZ, dW and dBias from x and dY.
class DirectConvNdGradient {
   public:
    struct Launch : DirectConvNdForward::Launch {
        uint32_t rows_per_set = 1;  // batch items a thread takes one after another, into one set of sums
        uint64_t sets = 0;          // sets of sums the launch stores; 0 without filter_gradient
    };

    // Compiles the kernels for spec on device_num. Throws as DirectConvNdForward does (DirectConvNd::validate,
    // DirectConvNd::gradientParts, DirectConvNd::emitGradient).
    // Where no one kernel's thread holds the filter with its sums and an activation, the gradient is several walks
    // (DirectConvNd::gradientParts), each a kernel of its own, run in their order:
    //   - dZ by a first kernel (dzKernel()): the window kernel (9 x 9 with ReLU); where no window thread holds the
    //     filter (11 x 11, 5 x 5 x 5), Z in parts: forward kernels of the filter's earlier taps (zKernels()), then the
    //     window kernel of its last taps, which goes on from their sums and stores dZ;
    //   - the sums from x and that dZ (from dY without a derivative) by kernels without a derivative: the earlier ones
    //     (sumsKernels(): the filter's first taps, for a filter no one thread holds the sums of), then this object's
    //     kernel, which has the filter's last taps and the bias' sum. Each is followed by its finish, which writes its
    //     taps of dW; they share the scratch.
    // run is the same call; what this class says of a kernel (layout, launchFor, registers, source) is of the last, and
    // the tuning (setStepsPerLane, setRowsPerSet) is that kernel's and sumsKernels()'.
    // With GradientSpec::derivative_from_result there is no walk for dZ and no forward kernels: the kernels are the
    // sums', the first taking dZ from dY and the result (and storing it, with store_dz, for those after it).
    DirectConvNdGradient(const DirectConvNd::GradientSpec& spec, int device_num);
    ~DirectConvNdGradient();
    DirectConvNdGradient(const DirectConvNdGradient&) = delete;
    DirectConvNdGradient& operator=(const DirectConvNdGradient&) = delete;

    // For the first active_rows batch items; nothing of the others is read or written.
    //   x, filter, channel_operands   the forward's
    //   dy       the gradient of the forward's y: its size and dtype
    //   dz       as dy; written where storesDz(), else not touched
    //   dw       [C, kernel..., 1] of filter_gradient_dtype, overwritten; with filter_gradient, else not touched
    //            (with groups of several channels the filter's shape, [C, kernel..., channels_per_group], and x has
    //            DirectConvNd::inputChannels channels)
    //   dbias    [C] of bias_gradient_dtype, overwritten; where biasGradient(), else not touched
    //   scratch  at least scratchElements(active_rows) FP32 elements (stream scratch pool material); not touched
    //            where that is 0
    //   result   the forward's y as it was stored: with GradientSpec::derivative_from_result, else not read
    // Two launches with filter_gradient (the kernel, the finish), else one; and those of every earlier walk. On zero
    // active rows nothing is launched and dw and dbias are not written.
    void run(const Tensor& x,
             const Tensor& filter,
             const std::vector<Tensor>& channel_operands,
             const Tensor& dy,
             Tensor& dz,
             Tensor& dw,
             Tensor& dbias,
             Tensor& scratch,
             uint64_t active_rows,
             Stream& stream,
             const Tensor* result = nullptr) const;

    // Of a forward on packed ragged rows (DirectConvNd::ForwardSpec::ragged; run is for the others): for the first
    // active_values values, which the first num_rows rows of offsets partition; nothing past them is read or written.
    //   x, offsets, filter, channel_operands   the forward's (DirectConvNdForward::runRagged)
    //   dy, dz, result   [A, C], as run's
    //   dw       the filter's layout and element count, of filter_gradient_dtype, overwritten: [C_in, R * m] where the
    //            forward reads its filter so (filter_transposed, the ragged mixing layer's GEMM layout)
    //   dbias, scratch   as run's; scratchElements(active_values)
    // The same kernels in the same order as run's, each on the offsets. A set of sums is a lane's, whatever rows its
    // values are of: sets are the launch's lanes, and the finish adds them in their order.
    void runRagged(const Tensor& x,
                   const Tensor& offsets,
                   const Tensor& filter,
                   const std::vector<Tensor>& channel_operands,
                   const Tensor& dy,
                   Tensor& dz,
                   Tensor& dw,
                   Tensor& dbias,
                   Tensor& scratch,
                   uint64_t active_values,
                   uint64_t num_rows,
                   Stream& stream,
                   const Tensor* result = nullptr) const;

    // FP32 elements of scratch a run on active_rows batch items (on ragged rows, runRagged on that many active
    // values) needs: its sets of taps + 1 sums a channel (with filter_gradient), and where Z is taken in parts and dZ
    // is not FP32, a sum for every element of dZ; the most of its kernels', which use it one after another.
    [[nodiscard]] uint64_t scratchElements(uint64_t active_rows) const;
    // The kernel's launch. Its lanes: DirectConvNdForward::launchFor's rule on this kernel's blocks (measured on this
    // kernel too: within 2.4 % of the best of three lane lengths by the geometric mean of 46 rows without an
    // activation, zip 2116, and 2.2 % of 42 with ReLU, zip 2114).
    //
    // Then, with sums, whether threads take several batch items into one set:
    //   - a launch of one lane a batch item and at least DirectConvNd::kGradientRowsMinRounds rounds of the device;
    //   - a launch of several lanes and at least DirectConvNd::kGradientOneLaneMinRounds rounds, which then takes
    //     one lane;
    //   - a launch of several lanes and at least DirectConvNd::kGradientLanesMinRounds rounds, which keeps them
    //     (where the one above has not given it several);
    // each with the most batch items a set, up to DirectConvNd::kGradientMaxRowsPerSet, for which the rounds at those
    // lanes times the items are what they are at one item, and only where that is two or more. Six rounds of a walk
    // are then one round of six walks with a sixth of the sets.
    // Measured (RTX 5090; Log36 to Log38), against one item a set on the same kernel (zip 2128):
    //   - one lane, two rounds, two items: 7x7 on 384 at 28 wide with ReLU 55.4 us for 57.2 in BF16 and 75.6 for 76.6
    //     in FP32, at 14 wide 27.8 for 29.1 and 27.6 for 30.2; 5x5 on 1024 without an activation 69.7 for 72.7 in
    //     BF16. All five rows that have it.
    //   - one lane, three rounds and more: 7x7 on 1024 with ReLU, six items, 146 for 177 in BF16 and 204 for 274 in
    //     FP32; 9x9 on 384 without an activation, three, 57 for 67 and 55 for 69; 3x3x3 on 128 at 8x28x28, three,
    //     33.6 for 35.3 with ReLU and 24.7 for 27.8 without in BF16 (47.2 for 47.0 and 34.3 for 35.8 in FP32).
    //   - several lanes, five rounds, to one lane: 3x3 on 1024 with ReLU, two items, 101 for 108 and 207 for 244.
    //   - several lanes kept, three rounds, three items: 3x3x3 on 64 at 8x28x28 (two lanes) 21.6 for 23.6 with ReLU
    //     and 17.5 for 20.2 without in BF16, 24.0 for 27.7 and 20.1 for 22.7 in FP32; 7x7 on 384 without an
    //     activation (two lanes) 40.5 for 41.7 and 51.5 for 56.3. At two rounds two items were 3 and 5 % slower on
    //     3x3 at dilation 2 (three lanes) and 5 % faster on 5x5 on 384: no rule there.
    //   - under a round (32 and 96 channels) two items a set were from 16 % faster to 14 % slower: no rule there.
    // grid_blocks is ceil(active_rows / rows_per_set) * lanes * layout().blocks_per_lane.
    // On ragged rows the argument is the active values, the one walk there is (DirectConvNdForward::launchFor): lanes
    // by the rule, a set a lane (rows_per_set 1), grid_blocks lanes * layout().blocks_per_lane. Not measured yet.
    [[nodiscard]] Launch launchFor(uint64_t active_rows) const;
    // Tuning: the steps a lane takes; the batch items a thread takes (with any lanes; 1 is the lanes rule's launch).
    // 0: the rule.
    void setStepsPerLane(uint32_t steps);
    void setRowsPerSet(uint32_t rows);

    [[nodiscard]] const DirectConvNd::GradientSpec& spec() const { return spec_; }
    [[nodiscard]] const std::string& source() const { return source_.source; }
    [[nodiscard]] const DirectConvNd::ForwardLayout& layout() const { return source_.layout; }
    [[nodiscard]] bool storesDz() const {
        return dz_kernel_ != nullptr || source_.stores_dz || (!sums_kernels_.empty() && sums_kernels_.front()->source_.stores_dz);
    }
    // Whether run reads `result` (GradientSpec::derivative_from_result with a derivative).
    [[nodiscard]] bool readsResult() const { return source_.reads_result || (!sums_kernels_.empty() && sums_kernels_.front()->source_.reads_result); }
    // The kernel that stores dZ where the gradient is several walks; else null.
    [[nodiscard]] const DirectConvNdGradient* dzKernel() const { return dz_kernel_.get(); }
    // The forward kernels that run first where Z is taken in parts (DirectConvNd::gradientZParts): the filter's
    // earlier taps, in their order. dZ's kernel (dzKernel(), or this object's where the gradient is dZ alone) has the
    // filter's last taps. Empty otherwise. Each is launched by its own rule.
    [[nodiscard]] const std::vector<std::unique_ptr<DirectConvNdForward>>& zKernels() const { return z_kernels_; }
    // The kernels of the sums that run before this object's (the filter's earlier taps); empty where one kernel holds
    // the sums.
    [[nodiscard]] const std::vector<std::unique_ptr<DirectConvNdGradient>>& sumsKernels() const { return sums_kernels_; }
    [[nodiscard]] bool biasGradient() const { return source_.bias_gradient; }
    [[nodiscard]] uint32_t blocksPerSm() const { return kernel_.blocks_per_sm; }
    [[nodiscard]] uint64_t residentBlocks() const { return kernel_.resident_blocks; }
    [[nodiscard]] uint32_t registersPerThread() const { return kernel_.registers_per_thread; }
    [[nodiscard]] uint32_t localBytesPerThread() const { return kernel_.local_bytes_per_thread; }
    [[nodiscard]] double compileMilliseconds() const {
        double total = kernel_.compile_ms + finish_.compile_ms + (dz_kernel_ != nullptr ? dz_kernel_->compileMilliseconds() : 0.0);
        for (const std::unique_ptr<DirectConvNdForward>& kernel : z_kernels_) total += kernel->compileMilliseconds();
        for (const std::unique_ptr<DirectConvNdGradient>& kernel : sums_kernels_) total += kernel->compileMilliseconds();
        return total;
    }

   private:
    // run's and runRagged's: every walk in its order. offsets: null on a dense spec, where `active` is the batch
    // items; else the active values, with num_rows.
    void runAll(const Tensor& x,
                const Tensor* offsets,
                const Tensor& filter,
                const std::vector<Tensor>& channel_operands,
                const Tensor& dy,
                Tensor& dz,
                Tensor& dw,
                Tensor& dbias,
                Tensor& scratch,
                uint64_t active,
                uint64_t num_rows,
                Stream& stream,
                const Tensor* result) const;
    // One kernel's launch (and the finish of its sums): of a gradient that is one walk. offsets, num_rows: runAll's.
    void runKernel(const Tensor& x,
                   const Tensor* offsets,
                   const Tensor& filter,
                   const std::vector<Tensor>& channel_operands,
                   const Tensor& dy,
                   Tensor& dz,
                   Tensor& dw,
                   Tensor& dbias,
                   Tensor& scratch,
                   uint64_t active_rows,
                   uint64_t num_rows,
                   Stream& stream,
                   const Tensor* result) const;
    DirectConvNdGradient(const std::vector<DirectConvNd::GradientSpec>& parts, const DirectConvNd::GradientSpec& spec, int device_num);

    std::vector<std::unique_ptr<DirectConvNdForward>> z_kernels_;     // Z's earlier taps, where it is taken in parts
    std::unique_ptr<DirectConvNdGradient> dz_kernel_;                 // the first walk, where dZ has one of its own
    std::vector<std::unique_ptr<DirectConvNdGradient>> sums_kernels_;  // the sums' walks before this object's
    DirectConvNd::GradientSpec spec_;                                 // as asked; source_ is of the last of its parts
    DirectConvNd::GradientSource source_;
    int device_num_ = 0;
    DirectConv1dKernel kernel_;
    DirectConv1dKernel finish_;  // no module without filter_gradient
    uint32_t steps_per_lane_ = 0;  // 0: the rule
    uint32_t rows_per_set_ = 0;    // 0: the rule
};

}  // namespace ThorImplementation

#pragma once

// Source generator for Thor's direct depthwise convolution kernels of rank 2 and 3 on dense channels-last tensors:
//
//   x [N, H, W, C] or [N, D, H, W, C], filter [C, kH, kW, 1] or [C, kD, kH, kW, 1], y [N, H_out, W_out, C] or
//   [N, D_out, H_out, W_out, C]
//
//   y[n, o..., c] = epilogue(sum over taps t... of filter[c, t...] * x[n, o * stride - pre_padding + t * dilation, c])
//
// where a tap outside the tensor reads zero. Any stride, dilation and padding on each axis. The forward; and the
// backward in two launches (plans/Thor_Convolution_Performance_Log31, section 5): the gradient kernel (GradientSpec),
// which takes dZ = dY * derivative of the epilogue and sums the gradients of the filter and the bias, and the
// gradient of x from dZ, which is the forward's kernel on a spec of its own (inputGradientSpec; strides of 1 so far).
// The rank-1 kernels are DirectConv1dSource.h's (ChannelsLastForwardSpec), whose walk this one
// carries to more axes.
//
// Two kernels of the same sums, the same bits (ForwardSpec::form): the window kernel, which runs wherever a thread
// can hold its filter (preferredForm), and the ring kernel for the filters past that. Measured on an RTX 5090 (zip
// 2105; plans/Thor_Convolution_Performance_Log31): on the 42 benchmark rows that have a window kernel it was the
// faster on 40 and within 3 % on two; the ring kernel took 1.8 to 2.9 times as long from 25 taps in BF16.
//
// The ring kernel. Layout of the work:
//   - The first spatial axis (H at rank 2, D at rank 3) is the walk axis; the others are the inner axes.
//   - A block is one batch item, a lane of walk steps (outputs along the walk axis), a tile of outputs on the inner
//     axes and a slice of packets_per_block packets of P adjacent channels. A thread is one output position of the
//     tile times one packet. Depthwise channels do not meet, so a slice costs nothing at its edges.
//   - The block keeps the input rows its taps reach along the walk axis in a ring in its shared memory, decoded to
//     FP32: ring_rows rows (a row is the slab: the input positions the tile's taps reach on the inner axes, times the
//     slice's channels). A step sums its outputs from the ring, the taps in the filter's order (walk axis outermost),
//     in FP32 with fmaf; applies the epilogue and stores one packet a thread; puts the rows the next step needs that
//     the ring does not hold, stride of them, into the ring's rows no tap of this step reads; then one
//     __syncthreads. So every x a lane reads is loaded from the tensor once, and every y stored once.
//   - Those rows' loads are issued rows_ahead steps before the step that reads them and wait in registers. With 1
//     a step waits at its barrier for the loads it issued; measured, more does not pay (kPreferredRowsAhead).
//   - A slab is wider than its tile by the filter's reach: where a tile is a whole axis that part is the padding
//     (zeros, never loaded), else it is input the next tile loads too. The slab's positions are dealt to the tile's
//     threads in order, loads_per_row of them a thread.
//   - A lane's first step is preceded by the rows it reads ((kernel - 1) * dilation + 1 of them): what cutting the
//     walk axis into lanes costs.
//   - The filter's taps of a thread's P channels are in registers where taps * P is at most
//     kFilterRegisterBudget, else in the block's shared memory beside the ring (a load a tap more).
//   - Every load is of a position of the block's own batch item, or is not made (zero): nothing outside the active
//     batch items is read, and nothing outside their outputs written.
//
// The geometry, the dtypes, the epilogue and the block's shape are constants of the source. The active batch items and
// the steps a lane are launch arguments.
//
// Measured once (zip 2102, RTX 5090; plans/Thor_Convolution_Performance_Log30): every tap of every output is a load
// from shared memory, and with the filter there too it is two. At 3x3 that is nothing beside the tensors (the
// kernel runs at a copy's rate); from 25 taps it is what the kernel's time follows, whatever the block. Positions
// of a slab that no output reads (a stride past the filter's reach, or a stride and a dilation with a common
// factor) are loaded like the others.
//
// The window kernel: no shared memory and no barrier; a thread's taps are in its registers.
//   - A thread is one channel (P adjacent ones where a spec sets its shape) and window_outputs adjacent outputs on
//     the last axis, at one output of the middle axis at rank 3, walking the first axis. Adjacent threads are
//     adjacent channels, so a warp's load of one position is one run of the tensor.
//   - It keeps the inputs its taps reach in registers, decoded to FP32: (kernel - 1) * dilation + 1 rows along the
//     walk, the kernel's rows of the middle axis at rank 3, and (window_outputs - 1) * stride + (kernel - 1) *
//     dilation + 1 columns of the last axis. A step sums its outputs from them (each tap a register, so a value it
//     loaded is used by up to kernel-of-the-last-axis outputs and by every later step that reaches its row), stores
//     them, and takes in the rows the next step needs, whose loads it issued before its own sums.
//   - The filter's taps of its channels are in registers too. The window, the rows on their way in, the filter and
//     the sums together are at most kWindowValueLimit FP32 values a thread: larger filters have no window kernel.
//   - The step loop is written out once for every place the oldest row can be among the rows it keeps (as many
//     times as the window has rows where the stride is 1), so no value moves between registers.
//   - An input is loaded once by every thread whose window holds it: about (outputs + kernel - 1) / outputs times
//     on the last axis, and kernel times on the middle axis at rank 3.
//   - Every load is of a position of the block's own batch item, or is not made, as in the ring kernel.
// Measured (zip 2105): what a shape costs is its registers. The compiled kernels took 10 to 25 registers more than
// the values counted here, and a device with 64 K registers an SM keeps six blocks of 64 threads up to 170 of them:
// 3x3x3 in BF16 at seven outputs (166 registers) took half the time of eight (180, four blocks an SM). Within that,
// more outputs a thread were faster (5x5: two, four, seven outputs 1.33, 1.14, 1.00 of the time), and more channels a
// thread never were by more than a run's noise, with two to four times the registers.

#include "DeepLearning/Implementation/Tensor/DataType.h"
#include "Utilities/Expression/DirectConv1dSource.h"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ThorImplementation::DirectConvNd {

using Epilogue = DirectConv1d::Epilogue;

inline constexpr uint32_t kMinRank = 2;
inline constexpr uint32_t kMaxRank = 3;
// The most threads a block has, and what its ring and filter may take of its shared memory (what a block has without
// asking the device for more).
inline constexpr uint32_t kMaxBlockThreads = 1024;
inline constexpr uint32_t kSharedBytes = 48 * 1024;
// preferredBlock's blocks are at most this many threads, and at rank 2 this much shared memory where the filter is
// in it. Rank 2's are from zip 2102's run. Threads: on the 28 x 28 rows whose blocks were 192 to 256 threads,
// blocks of 128 were 1 to 22 % faster on 10 of 11 and 4 % slower on one. Shared memory: with the filter in
// registers the blocks of four packets were the faster ones whatever their bytes (3x3 at stride 2: 36 KiB, 31 %
// faster than 9); with it in shared memory (BF16 at 5x5 and 7x7, C 384 and 1024) blocks of 28 to 41 KiB were 11 to
// 19 % slower than blocks of 7 to 10. Rank 3's threads are the first guess still.
inline constexpr uint32_t kPreferredBlockThreadsRank2 = 128;
inline constexpr uint32_t kPreferredSharedBytesRank2 = 16 * 1024;
inline constexpr uint32_t kPreferredBlockThreadsRank3 = 256;
// A thread's filter taps (taps * P floats) stay in registers up to this many. Not measured.
inline constexpr uint32_t kFilterRegisterBudget = 128;
// The steps ahead a row's loads are issued where the spec does not say, and the most. Zip 2102's run: 1 against 2
// is 0.995 on the 44 rows (geometric mean of the times), 0.81 to 1.07; 4 against 2 is 1.014. One has the fewest
// registers.
inline constexpr uint32_t kPreferredRowsAhead = 1;
inline constexpr uint32_t kMaxRowsAhead = 4;
// The most taps a filter has (the product of its sizes): the kernel is written out a tap at a time.
inline constexpr uint32_t kMaxTaps = 343;
// The window kernel: the most FP32 values a thread holds (windowValues), what the rule prefers (see the measurements
// above: 142 values were 166 registers and 155 were 180), the outputs a thread takes where the rule chooses (it takes
// the count in this range that wastes the fewest of the last axis' outputs, then the larger), and a block's threads
// where the spec does not set them. Blocks, zip 2108's run: 32 threads against 64 are 0.99 of the time (geometric mean
// of 46 rows; 0.85 to 1.04), 128 are 1.01 and 256 are 1.13 in BF16 (7x7 and 3x3x3: 1.3). Small blocks let the
// launch's lanes fill the device more exactly.
inline constexpr uint32_t kWindowValueLimit = 200;
inline constexpr uint32_t kWindowPreferredValues = 144;
inline constexpr uint32_t kWindowPreferredOutputsLow = 4;
inline constexpr uint32_t kWindowPreferredOutputsHigh = 8;
inline constexpr uint32_t kWindowMaxOutputs = 16;
inline constexpr uint32_t kWindowBlockThreads = 32;

enum class ForwardForm { Ring, Window };

struct ForwardSpec {
    DataType input_dtype = DataType::FP32;
    DataType filter_dtype = DataType::FP32;
    DataType output_dtype = DataType::FP32;
    uint64_t channels = 0;  // C: input channels == output channels == groups
    // One entry a spatial axis, outermost first: {H, W} or {D, H, W}.
    std::vector<uint64_t> input_size;
    std::vector<uint64_t> output_size;
    std::vector<uint32_t> kernel;
    std::vector<uint32_t> stride;
    std::vector<uint32_t> dilation;
    std::vector<uint32_t> pre_padding;  // zeros before the axis, 0 ... dilation * (kernel - 1)
    Epilogue epilogue;
    // The filter is read from its last tap to its first on every axis: the sums of the gradient of x
    // (inputGradientSpec).
    bool filter_flipped = false;
    // Which kernel; not set: preferredForm. A kernel's tuning fields are set with its form.
    std::optional<ForwardForm> form;
    // Tuning: the most channels a thread takes (1, 2, 4 or 8). The window kernel takes one where the rule chooses
    // its shape (preferredWindow); with window_outputs set it takes exactly what this allows.
    uint32_t max_packet_elements = 8;
    // The window kernel. Tuning: the outputs a thread takes on the last axis, 1 ... kWindowMaxOutputs; 0:
    // preferredWindow.
    uint32_t window_outputs = 0;
    // The window kernel. Tuning: a block's threads, a multiple of 32 up to kMaxBlockThreads; 0: kWindowBlockThreads.
    uint32_t window_block_threads = 0;
    // The ring kernel's:
    // Tuning: the outputs a block takes on each inner axis (rank - 1 entries); empty: preferredBlock.
    std::vector<uint32_t> tile;
    // Tuning: the packets of channels a block takes; 0: preferredBlock. Set with tile or not at all.
    uint32_t packets_per_block = 0;
    // Tuning: where a thread's filter taps are; not set: registers up to kFilterRegisterBudget.
    std::optional<bool> filter_in_registers;
    // Tuning: the steps before a row's first use that its loads are issued, 1 ... kMaxRowsAhead; 0: kPreferredRowsAhead.
    uint32_t rows_ahead = 0;
};

// A block's shape and what follows from it.
struct ForwardLayout {
    uint32_t rank = 0;
    uint32_t packet_elements = 0;    // P
    uint64_t channel_packets = 0;    // C / P
    uint32_t packets_per_block = 0;  // a slice
    uint64_t slices = 0;             // ceil(channel_packets / packets_per_block)
    std::vector<uint32_t> tile;      // inner axes: outputs a block takes
    std::vector<uint64_t> tiles;     // inner axes: ceil(output_size / tile)
    std::vector<uint32_t> slab;      // inner axes: input positions the tile's taps reach
    uint32_t tile_positions = 0;     // the product of tile
    uint32_t slab_positions = 0;     // the product of slab
    uint32_t loads_per_row = 0;      // slab positions a thread loads a row: ceil(slab_positions / tile_positions)
    uint32_t ring_rows = 0;          // (kernel - 1) * dilation + 1 + stride of the walk axis
    uint32_t warm_rows = 0;          // rows a lane loads before its first step: (kernel - 1) * dilation + 1
    uint32_t taps = 0;               // the product of kernel
    uint32_t rows_ahead = 0;         // steps before its first use a row's loads are issued
    bool filter_in_registers = true;
    uint32_t block_threads = 0;  // tile_positions * packets_per_block, in whole warps
    uint32_t shared_bytes = 0;   // the ring, and the filter where it is not in registers
    uint64_t blocks_per_lane = 0;  // the blocks of one batch item's lane: slices times the tiles
    // The window kernel's (form == Window; of the fields above it has rank, packet_elements, channel_packets,
    // warm_rows, taps, rows_ahead 1, filter_in_registers, block_threads and blocks_per_lane):
    ForwardForm form = ForwardForm::Ring;
    uint32_t window_outputs = 0;  // the outputs a thread takes on the last axis
    uint32_t window_columns = 0;  // the input positions of the last axis its taps reach
    uint32_t window_values = 0;   // FP32 values a thread holds (windowValues)
    uint64_t groups = 0;          // ceil(last axis' outputs / window_outputs)
    uint64_t lane_threads = 0;    // threads of one batch item's lane: (middle axis' outputs) * groups * packets
};

struct ForwardSource {
    std::string source;
    std::string kernel_name;
    ForwardLayout layout;
    uint32_t input_packet_bytes = 0;
    uint32_t output_packet_bytes = 0;
};

// Throws std::invalid_argument for a spec the kernel does not have.
void validate(const ForwardSpec& spec);

// Channels a thread takes: the largest power of two that divides C, keeps the input and output packets within 16
// bytes and is at most max_packet_elements.
[[nodiscard]] uint32_t packetElements(const ForwardSpec& spec);

// The block the rule gives a ring spec whose tile is not set: tile and packets_per_block. The most channels a
// packet first; then each inner axis whole where a block of one packet fits the rank's preferred threads and
// kSharedBytes (kPreferredSharedBytesRank2 at rank 2 with the filter in shared memory), else the even cut that loads
// the fewest positions, the largest of those; then the most packets that still fit, a divisor of the channel packets
// where one is at least half of that. Where no cut fits the preferred shared memory, the same within kSharedBytes.
struct Block {
    std::vector<uint32_t> tile;
    uint32_t packets_per_block = 0;
};
[[nodiscard]] Block preferredBlock(const ForwardSpec& spec);

// The window kernel's shape.
struct Window {
    uint32_t packet_elements = 0;
    uint32_t outputs = 0;
};
// FP32 values a thread of the window kernel holds with P channels and `outputs` outputs: the window, the rows a
// step takes in (they are loaded before the step's sums), the filter and the sums.
[[nodiscard]] uint64_t windowValues(const ForwardSpec& spec, uint32_t P, uint32_t outputs);
// The shape the rule gives a window spec whose window_outputs is not set: one channel a thread, and of
// kWindowPreferredOutputsLow ... kWindowPreferredOutputsHigh outputs within kWindowPreferredValues the count that
// wastes the fewest outputs of the last axis, the larger of equals. Where kWindowPreferredOutputsLow outputs are
// past kWindowPreferredValues: the most outputs within it; where one is: the most outputs (at most
// kWindowPreferredOutputsLow) within kWindowValueLimit. Throws std::invalid_argument where one output does not fit.
[[nodiscard]] Window preferredWindow(const ForwardSpec& spec);
// The kernel a spec whose form is not set runs on: the window kernel where a thread can hold the filter (one
// channel and one output within kWindowValueLimit), else the ring kernel.
[[nodiscard]] ForwardForm preferredForm(const ForwardSpec& spec);
// The spec whose forward is the gradient of forward's x from dZ, the gradient of its sums before the epilogue:
//   dX[n, i..., c] = sum over taps t... of filter[c, t...] * dZ[n, i + pre_padding - t * dilation, c]
// Its x is dZ (forward's output size and dtype), its y is dX (forward's input size and dtype), its filter is
// forward's read flipped, and it has no epilogue; the form and the tuning are the rule's. Every stride of forward
// must be 1 (std::invalid_argument otherwise: the kernel for the others is not written yet).
[[nodiscard]] ForwardSpec inputGradientSpec(const ForwardSpec& forward);

// The values the gradient kernel's outputs rule prefers a thread within, where the forward's has
// kWindowPreferredValues. Measured (zip 2114, RTX 5090; plans/Thor_Convolution_Performance_Log34): more outputs a
// thread were the faster wherever the SM held as many blocks, and that is most of the way to the limit, since the
// kernels with an activation compiled to 12 to 51 registers more than their values. 3x3x3 with ReLU: seven outputs
// (184 values, 225 to 234 registers) took 0.67 to 0.93 of four outputs' time (139 values, 176 to 182), both at 8
// blocks an SM. 7x7 with ReLU: four outputs (191 values) 58 us where two took 79 and one 140. 198 is the most values
// the rule takes (9x9 without an activation, three outputs, 229 to 241 registers). At the rule (zip 2116; Log35): the
// 18 rows without an activation whose outputs it took from four to seven or eight (7x7, 3x3x3) ran in 0.63 to 0.98
// of four outputs' time in the same run, 0.87 by the geometric mean. 199 values (3x3x3 with ReLU at eight outputs, 248
// to 254 registers) were no faster than seven outputs: 75 us for 74 in BF16, 110 for 100 in FP32.
inline constexpr uint32_t kGradientPreferredValues = 198;

// The gradient kernel: the window kernel's walk over x once more, for what the backward needs of it.
//   - Where the epilogue has a derivative (an activation), a thread sums Z of its outputs from its window as the
//     forward does, the same bits, and takes dZ = dY * derivative(Z). Without one dZ is dY: no filter is read, nothing
//     is summed for Z, and dZ is not stored (the gradient of x reads dY).
//   - store_dz: dZ is stored, in dY's dtype, for the gradient of x (inputGradientSpec's x).
//   - filter_gradient: a thread adds dZ * x of every tap of its outputs to taps + 1 sums in its registers (the last
//     the bias', the sum of dZ), over its lane, and stores them as one set (DirectConvText::gradientSumsFinishSource:
//     scratch[(set * (taps + 1) + sum) * C + channel]); the finish kernel adds the sets in a fixed order. dW and
//     dBias are the same bits for the same launch. No atomics. The sets are scratch written and read again, 8
//     (taps + 1) bytes a thread a lane, which at 7x7 on 1024 channels was 92 MB beside 154 MB of x, dY and dZ (zip
//     2114; Log34); the second kernel below stores one set for several batch items.
// A thread is one channel. Its values: the window and the rows on their way in, dY of its outputs and of the next
// step's (loaded a step ahead, as the rows are), with a derivative the filter and the sums of Z, with filter_gradient
// the taps + 1 sums; within kWindowValueLimit, the outputs by preferredWindow's rule on that count with
// kGradientPreferredValues for what it prefers. A filter whose one-output thread is past the limit has no gradient
// kernel yet.
// A step makes no load after a store and no branch among its sums. Measured before that (zip 2111, RTX 5090;
// plans/Thor_Convolution_Performance_Log33): with each output's dY loaded after the store of the one before's dZ, a
// step waited for its loads one after another (3x3 with ReLU in L2: eight outputs a thread 54 us where four took 29
// and the forward 15); with each output's terms under its own check, the kernel took 75 to 80 registers more than
// its values (7x7: 134 values, 214 registers). As it is now (zip 2114; Log34): the FP32 rows with ReLU that wait for
// memory at 1.1 to 1.5 TB/s of x, dY and dZ, and with the gradient of x ahead of cuDNN's layer backward on all 40 rows
// that have one.
struct GradientSpec {
    // The forward whose gradients these are: geometry, dtypes (dY and dZ have the output's), epilogue. Of its tuning,
    // window_outputs and window_block_threads are the gradient kernel's; form must be the window kernel's or not set.
    ForwardSpec forward;
    bool store_dz = true;
    bool filter_gradient = true;
    DataType filter_gradient_dtype = DataType::FP32;
    DataType bias_gradient_dtype = DataType::FP32;  // written where the epilogue has a bias operand
};

struct GradientSource {
    std::string source;
    std::string kernel_name;
    ForwardLayout layout;       // as the window kernel's; window_values is the gradient kernel's count
    bool sums_z = false;        // the epilogue has a derivative
    bool stores_dz = false;     // store_dz and sums_z
    bool bias_gradient = false; // filter_gradient and the epilogue has a bias operand
    uint64_t sets_per_lane = 0; // sets of sums a lane's threads store: layout.lane_threads / C
    std::string rows_source;    // the kernel whose threads take several batch items a set; empty without filter_gradient
    std::string rows_kernel_name;
    std::string finish_source;  // empty without filter_gradient
    std::string finish_kernel_name;
    uint64_t finish_threads = 0;  // in blocks of kGradientFinishBlockThreads
};
inline constexpr uint32_t kGradientFinishBlockThreads = 256;
// The most batch items the launch rule gives a thread (DirectConvNdGradient::launchFor): a sum in a register is then of
// at most this many walks' terms. And the rounds of the device a launch has before the rule gives a thread several:
// of a launch at one lane a batch item, and of one at several lanes, which then takes one lane.
inline constexpr uint32_t kGradientMaxRowsPerSet = 16;
inline constexpr uint32_t kGradientRowsMinRounds = 3;
inline constexpr uint32_t kGradientOneLaneMinRounds = 5;

// Throws std::invalid_argument for a spec the kernel does not have: forward's own (validate), a ring form, nothing to
// do (no derivative and no filter_gradient), store_dz without a derivative, gradient dtypes that are not values, an
// epilogue bias_operand that names no operand, or a filter no thread holds.
void validate(const GradientSpec& spec);
// FP32 values a thread of the gradient kernel holds with `outputs` outputs.
[[nodiscard]] uint64_t gradientValues(const GradientSpec& spec, uint32_t outputs);
// The kernel (kernel_name: thor_direct_convnd_window_gradient):
//   void <kernel_name>(const X* x, const F* filter, <one const E* per epilogue operand>, const Y* dy, Y* dz,
//                      float* sums, unsigned int active_rows, unsigned int steps_per_lane)
// launched as the forward's; filter and the operands are not read without a derivative, dz is not written unless
// stores_dz, sums not without filter_gradient (those may be null). sums: active_rows * lanes * sets_per_lane sets.
// The second kernel (rows_kernel_name: thor_direct_convnd_window_gradient_rows; with filter_gradient) has one more
// argument at the end, unsigned int rows_per_set (at least 1), and the same walk inside a loop over batch items: a
// thread takes its lane of rows_per_set of them one after another, the last threads of what is left of active_rows,
// and stores one set of sums for them. Its blocks are ceil(active_rows / rows_per_set) * lanes *
// layout.blocks_per_lane, its sets ceil(active_rows / rows_per_set) * lanes * sets_per_lane. It is a second text and
// not this one with rows_per_set 1 because the walk compiled worse inside the loop: at one batch item a thread the
// 3x3x3 kernels took 1.3 to 1.5 times as long in BF16, and kernels near a thread's registers went to all 255 of them
// (zip 2119, RTX 5090; plans/Thor_Convolution_Performance_Log36). The SASS of 3x3x3 on 128 channels in BF16 (zip
// 2125; Log37): no spill in either; in this kernel every check of a next step's load is a predicate, and the loads'
// decodes are at the end of the step; in the second, ten of a third step's 27 loads were each behind a branch of
// their own with the address worked out again from the thread's index (four 64-bit multiplies) and the decode on the
// line after the load, where a thread waits for it: ten waits in turn where the first kernel has all its loads in
// flight. FP32 has no decode, and was not slower. So the second kernel holds a step's loads as they were loaded and
// decodes them where the window takes them in (emitWindowForward's held_loads); whether that is the whole of it is
// the run's to say, and the first kernel stays as it was until it has.
// The finish kernel: DirectConvText::gradientSumsFinishSource's.
[[nodiscard]] GradientSource emitGradient(const GradientSpec& spec);

// The layout of spec's block (the rule's, or the one it sets). Throws std::invalid_argument where a set block has
// more than kMaxBlockThreads threads or needs more than kSharedBytes, and where a set window holds more than
// kWindowValueLimit values.
[[nodiscard]] ForwardLayout forwardLayout(const ForwardSpec& spec);

// The kernel (kernel_name: thor_direct_convnd_forward, or thor_direct_convnd_window_forward):
//   void <kernel_name>(const X* x, const F* filter, <one const E* per epilogue operand>, Y* y,
//                      unsigned int active_rows, unsigned int steps_per_lane)
// launched on active_rows * ceil(output_size[0] / steps_per_lane) * layout.blocks_per_lane blocks of
// layout.block_threads threads. x and y aligned to their packets.
[[nodiscard]] ForwardSource emitForward(const ForwardSpec& spec);

}  // namespace ThorImplementation::DirectConvNd
